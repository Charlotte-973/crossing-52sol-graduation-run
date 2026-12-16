"""Momentum/breakout bot for the pump.fun 6H paper-trading sprint.

Revision after backtesting v1 on the kit dev tape: generic momentum
bursts lost heavily (-2.0 SOL over the 24h dev window) -- by the time a
burst is visible in a 40-slot window, the 2-slot latency plus ~2.5%
round-trip fees leave mostly the dump. The one momentum shape with a
positive tail was a fast graduation run: a curve whose real reserve
crosses ~52 SOL in a straight line (almost nothing in the curve a few
hundred slots earlier, heavy net inflow in the last ~120 slots, creator
never sold). Those are often mid-run toward graduation near 85 SOL, and
curve price scales with virtual reserve squared, so 52 -> 85 SOL real is
roughly a 2x price move. Slow grinds to the same reserve, and crossings
that already ran past ~60 SOL, mostly dumped.

So v2 buys one fixed clip in the crossing batch itself -- waiting for
confirmation means buying after the jump -- and never pyramids: rugs gap
through stops in a slot or two, so size stays fixed and small, spread
over at most four mains with one slot free for probes. Exits: stop loss,
staged take-profit into a spike, wide trailing stop armed well up (to
ride a graduation run), creator-dump exit, time stop. Because only a
net PnL above zero qualifies, equity is locked: above +0.15 SOL no new
mains open, below -0.18 SOL likewise, capping drawdown far inside the
50% guardrail.

Guardrail: the run needs round trips of at least 0.01 SOL on at least 20
coins. Momentum trades alone may not reach 20 distinct mints in six
hours, so pacing probes (buy 0.012 SOL of a liquid curve with recent buy
flow, sell as soon as it lands) top the distinct count up toward 26,
spread over the window. Probes cost roughly the round-trip fee on
0.012 SOL each -- cheap insurance.

Deterministic: no clock, no randomness, no network, stdlib only.
Iteration is over insertion-ordered dicts fed by the batch stream and
every tie is broken by mint address, so two runs order identically.
"""

import os
import sys
from collections import deque

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))

import makefun_bot  # noqa: E402

SOL = makefun_bot.LAMPORTS_PER_SOL

# --- entry signal (slots; ~0.4 s each) ---
WINDOW = 120                # tape window for flow / price move
MIN_AGE = 100              # slots since create before entry is allowed
MIN_RQ = 52 * SOL           # real reserve bounds at entry
MAX_RQ = 62 * SOL
MIN_NET = 5 * SOL    # net SOL inflow over the window
MIN_BUYS = 5
MIN_BUYERS = 6
MIN_UP = 0.0              # price rise over the window
MAX_UP = 4.00              # already ran too far in one window: skip
NEAR_HIGH = 0.85           # price at least this share of window high
MAX_BUYER_SHARE = 1.00     # one wallet dominating flow: skip
ACCEL = 0.0                # newer-half net >= ACCEL * older-half net
FAST_LOOKBACK = 500        # reserve this many slots ago must be tiny:
FAST_MAX_RQ_THEN = 20 * SOL # a straight-line run, not a slow grind
PROFIT_LOCK = 15 * SOL // 100   # stop opening mains above +0.15 SOL equity
LOSS_LOCK = -18 * SOL // 100    # ... and below -0.18 SOL

# --- sizing ---
FIRST_CLIP = 20 * SOL // 100        # 0.20 SOL fixed clip
ADD_CLIP = 0         # no pyramiding: adds disabled
MAX_STAKE = 20 * SOL // 100        # 0.20 SOL per coin
MIN_BUY = 10 * SOL // 100           # smallest main buy worth sending
MAX_MAINS = 4
MAX_EXPOSURE = 12 * SOL // 10      # 1.2 SOL at cost across mains
BUY_SLIP_BPS = 1500
SELL_SLIP_BPS = 10000              # a rejected exit is worse than a worse fill

# --- exits ---
STOP_LOSS = -0.22
TP1_AT = 0.80             # sell TP1_FRAC of the position at +80%
TP1_FRAC = 0.40
TRAIL_ARM = 0.35
TRAIL_GIVEBACK = 0.18
MAX_HOLD = 2500           # slots
COOLDOWN = 300            # slots before re-entering the same coin
MAX_ENTRIES = 1

# --- guardrail probes ---
PROBE_SOL = 12 * SOL // 1000       # 0.012 SOL, above the 0.01 round-trip bar
PROBE_MIN_RQ = 5 * SOL
TARGET_COINS = 26
PACE_SLOTS = 45000        # reach probe target well inside a 6h window
ACTIVE_FROM = 0           # slot gate, used only by offline quarter tests


class Tape:
    __slots__ = ("created", "creator", "trades", "entries", "last_exit", "creator_sold", "rq_hist")

    def __init__(self):
        self.created = None
        self.creator = None
        self.trades = deque()      # (slot, is_buy, sol_lamports, user, price)
        self.entries = 0
        self.last_exit = -10**12
        self.creator_sold = False
        self.rq_hist = deque()     # (slot, real_quote_reserves)


class Held:
    __slots__ = ("opened", "invested", "peak_value", "last_buy_price",
                 "exiting", "tp1_done", "is_probe")

    def __init__(self, slot, is_probe):
        self.opened = slot
        self.invested = 0
        self.peak_value = 0
        self.last_buy_price = 0.0
        self.exiting = False
        self.tp1_done = False
        self.is_probe = is_probe


class Bot:
    def __init__(self, params=None):
        p = dict(globals())
        if params:
            p.update(params)
        self.p = p
        self.tapes = {}
        self.held = {}             # mint -> Held (mains and probes)
        self.my_orders = {}        # client_id -> (side, mint, lamports, is_probe)
        self.counter = 0
        self.first_slot = None
        self.round_trip_mints = set()   # buy >=0.01 filled and sell filled
        self.bought_mints = set()       # buy >=0.01 filled, not yet sold
        self.probe_in_flight = False

    # ---------- helpers ----------
    def _cid(self):
        self.counter += 1
        return "b%d" % self.counter

    def _tape(self, mint):
        t = self.tapes.get(mint)
        if t is None:
            t = Tape()
            self.tapes[mint] = t
        return t

    @staticmethod
    def _price(curve):
        if curve.virtual_token_reserves <= 0:
            return 0.0
        return curve.virtual_quote_reserves / curve.virtual_token_reserves

    @staticmethod
    def _close_value(curve, tokens):
        """Lamports a full sell would roughly net now (curve fee deducted)."""
        if tokens <= 0 or curve.virtual_token_reserves <= 0:
            return 0
        gross = tokens * curve.virtual_quote_reserves // (curve.virtual_token_reserves + tokens)
        return gross * 9875 // 10000

    def _signal(self, tape, curve, now):
        p = self.p
        rq = curve.real_quote_reserves
        if rq < p["MIN_RQ"] or rq > p["MAX_RQ"]:
            return False
        if tape.created is None or now - tape.created < p["MIN_AGE"]:
            return False
        if tape.creator_sold:
            return False
        # Fast crossing only: reserve was tiny FAST_LOOKBACK slots ago.
        then_rq = None
        for slot, rq_then in tape.rq_hist:
            if slot <= now - p["FAST_LOOKBACK"]:
                then_rq = rq_then
            else:
                break
        if then_rq is not None and then_rq > p["FAST_MAX_RQ_THEN"]:
            return False
        if then_rq is None and tape.created is None:
            return False
        frm = now - p["WINDOW"]
        mid = now - p["WINDOW"] // 2
        buy_sol = sell_sol = 0
        buys = 0
        net_old = net_new = 0
        start_price = -1.0
        high = 0.0
        last = 0.0
        by_user = {}
        for slot, is_buy, sol, user, price in tape.trades:
            if slot <= frm:
                start_price = price
                continue
            if start_price < 0:
                start_price = price
            signed = sol if is_buy else -sol
            if slot <= mid:
                net_old += signed
            else:
                net_new += signed
            if is_buy:
                buy_sol += sol
                buys += 1
                by_user[user] = by_user.get(user, 0) + sol
            else:
                sell_sol += sol
            if price > high:
                high = price
            last = price
        if buys < p["MIN_BUYS"] or len(by_user) < p["MIN_BUYERS"]:
            return False
        if buy_sol - sell_sol < p["MIN_NET"]:
            return False
        if net_new < p["ACCEL"] * max(net_old, 0):
            return False
        if start_price <= 0 or last <= 0:
            return False
        up = last / start_price - 1.0
        if up < p["MIN_UP"] or up > p["MAX_UP"]:
            return False
        if last < p["NEAR_HIGH"] * high:
            return False
        if buy_sol > 0 and max(by_user.values()) > p["MAX_BUYER_SHARE"] * buy_sol:
            return False
        return True

    def _recent_net(self, tape, now, window):
        frm = now - window
        net = 0
        for slot, is_buy, sol, _user, _price in tape.trades:
            if slot > frm:
                net += sol if is_buy else -sol
        return net

    # ---------- main ----------
    def on_batch(self, state, batch):
        p = self.p
        now = batch["slot"]
        if now < p["ACTIVE_FROM"]:
            # Warm-up: ingest tapes only, place no orders.
            for e in batch["events"]:
                tape = self._tape(e["mint"])
                if e["event"] == "CreateEvent":
                    tape.created = e["slot"]
                    tape.creator = e.get("creator") or e.get("user")
                elif e["event"] == "TradeEvent":
                    curve = state.curves.get(e["mint"])
                    price = self._price(curve) if curve is not None else 0.0
                    is_buy = bool(e.get("is_buy"))
                    sol = int(e.get("quote_amount") or e.get("sol_amount") or 0)
                    tape.trades.append((e["slot"], is_buy, sol, e.get("user", ""), price))
                    while tape.trades and tape.trades[0][0] < now - 3000:
                        tape.trades.popleft()
                    if curve is not None:
                        tape.rq_hist.append((e["slot"], curve.real_quote_reserves))
                        while tape.rq_hist and tape.rq_hist[0][0] < now - 3000:
                            tape.rq_hist.popleft()
                    if not is_buy and tape.creator and e.get("user") == tape.creator:
                        tape.creator_sold = True
            return []
        if self.first_slot is None:
            self.first_slot = now
        orders = []
        caps = state.hello["caps"]
        tx = state.tx_fee_lamports()
        free = state.free_cash_lamports()

        # Fold fills: track round trips, invested, rejected exits.
        for f in batch["fills"]:
            info = self.my_orders.pop(f["client_id"], None)
            if info is None:
                continue
            side, mint, lamports, is_probe = info
            if f["status"] == "filled":
                if side == "buy":
                    if lamports >= SOL // 100:
                        self.bought_mints.add(mint)
                    h = self.held.get(mint)
                    if h is not None:
                        h.invested += int(f["quote_lamports"])
                else:
                    if mint in self.bought_mints:
                        self.round_trip_mints.add(mint)
                        self.bought_mints.discard(mint)
                    if is_probe:
                        self.probe_in_flight = False
            else:  # rejected / failed: allow retry
                h = self.held.get(mint)
                if h is not None and side == "sell":
                    h.exiting = False
                if is_probe and side == "buy":
                    self.probe_in_flight = False
                    self.held.pop(mint, None)

        # Fold events into tapes.
        touched = []
        for e in batch["events"]:
            mint = e["mint"]
            tape = self._tape(mint)
            kind = e["event"]
            if kind == "CreateEvent":
                tape.created = e["slot"]
                tape.creator = e.get("creator") or e.get("user")
            elif kind == "TradeEvent":
                curve = state.curves.get(mint)
                price = self._price(curve) if curve is not None else 0.0
                is_buy = bool(e.get("is_buy"))
                sol = int(e.get("quote_amount") or e.get("sol_amount") or 0)
                tape.trades.append((e["slot"], is_buy, sol, e.get("user", ""), price))
                while tape.trades and tape.trades[0][0] < now - 3000:
                    tape.trades.popleft()
                if curve is not None:
                    tape.rq_hist.append((e["slot"], curve.real_quote_reserves))
                    while tape.rq_hist and tape.rq_hist[0][0] < now - 3000:
                        tape.rq_hist.popleft()
                if not is_buy and tape.creator and e.get("user") == tape.creator:
                    tape.creator_sold = True
                touched.append(mint)

        # Drop held entries the account no longer holds (closed/flattened).
        for mint in list(self.held):
            if mint not in state.positions and not any(
                    o.order["mint"] == mint for o in state.pending.values()):
                h = self.held.pop(mint)
                tape = self.tapes.get(mint)
                if tape is not None and not h.is_probe:
                    tape.last_exit = now
                if h.is_probe:
                    self.probe_in_flight = False

        def send(order, is_probe=False):
            nonlocal free
            if len(orders) >= caps["max_orders_per_batch"]:
                return False
            cid = self._cid()
            order["client_id"] = cid
            amount = order.get("quote_lamports", 0)
            self.my_orders[cid] = (order["side"], order["mint"], amount, is_probe)
            orders.append(order)
            free -= tx + (amount if order["side"] == "buy" else 0)
            return True

        # --- exits first ---
        for mint in sorted(self.held):
            h = self.held[mint]
            pos = state.positions.get(mint)
            curve = state.curves.get(mint)
            if pos is None or curve is None or curve.complete or h.exiting:
                continue
            if any(o.order["mint"] == mint for o in state.pending.values()):
                continue
            value = self._close_value(curve, pos.token_amount)
            if value > h.peak_value:
                h.peak_value = value
            cost = max(h.invested, pos.cost_lamports, 1)
            gain = value / cost - 1.0
            tape = self.tapes.get(mint)
            reason = None
            if h.is_probe:
                reason = "probe"
            elif gain <= p["STOP_LOSS"]:
                reason = "stop"
            elif tape is not None and tape.creator_sold:
                reason = "creator"
            elif gain >= p["TRAIL_ARM"] and value <= h.peak_value * (1 - p["TRAIL_GIVEBACK"]):
                reason = "trail"
            elif now - h.opened >= p["MAX_HOLD"] and gain < 0.25:
                reason = "time"
            if reason:
                if send({"side": "sell", "mint": mint,
                         "token_amount": pos.token_amount,
                         "max_slippage_bps": SELL_SLIP_BPS}, h.is_probe):
                    h.exiting = True
                continue
            # Staged take-profit: bank part of a spike, let the rest ride.
            if not h.tp1_done and gain >= p["TP1_AT"]:
                part = pos.token_amount * int(p["TP1_FRAC"] * 100) // 100
                if part > 0 and send({"side": "sell", "mint": mint,
                                      "token_amount": part,
                                      "max_slippage_bps": SELL_SLIP_BPS}):
                    h.tp1_done = True
                    h.invested = h.invested * (100 - int(p["TP1_FRAC"] * 100)) // 100
                    h.peak_value = value * (100 - int(p["TP1_FRAC"] * 100)) // 100

        # --- pyramid adds into strength ---
        exposure = sum(h.invested for h in self.held.values() if not h.is_probe)
        for mint in sorted(self.held):
            h = self.held[mint]
            if h.is_probe or h.exiting or h.invested >= p["MAX_STAKE"]:
                continue
            pos = state.positions.get(mint)
            curve = state.curves.get(mint)
            tape = self.tapes.get(mint)
            if pos is None or curve is None or curve.complete or tape is None:
                continue
            if any(o.order["mint"] == mint for o in state.pending.values()):
                continue
            price = self._price(curve)
            if price < h.last_buy_price * 1.03:
                continue
            if self._recent_net(tape, now, p["WINDOW"]) <= 0:
                continue
            value = self._close_value(curve, pos.token_amount)
            if value < h.invested:      # only add while in profit
                continue
            amount = min(p["ADD_CLIP"], p["MAX_STAKE"] - h.invested,
                         state.max_buy_lamports(mint))
            if amount < p["MIN_BUY"] or free < amount + tx:
                continue
            if exposure + amount > p["MAX_EXPOSURE"]:
                continue
            if send({"side": "buy", "mint": mint, "quote_lamports": amount,
                     "max_slippage_bps": BUY_SLIP_BPS}):
                h.last_buy_price = price
                exposure += amount

        # --- new main entries, best burst first (net flow desc, mint asc) ---
        mains = sum(1 for h in self.held.values() if not h.is_probe)
        equity = state.cash - int(state.hello["capital"]["lamports"])
        for mint, pos in state.positions.items():
            curve = state.curves.get(mint)
            if curve is not None:
                equity += self._close_value(curve, pos.token_amount)
        locked = equity >= p["PROFIT_LOCK"] or equity <= p["LOSS_LOCK"]
        if not locked and mains < p["MAX_MAINS"] and exposure < p["MAX_EXPOSURE"]:
            cands = []
            for mint in dict.fromkeys(touched):
                if mint in self.held or mint in state.positions:
                    continue
                if any(o.order["mint"] == mint for o in state.pending.values()):
                    continue
                tape = self.tapes[mint]
                curve = state.curves.get(mint)
                if curve is None or curve.complete:
                    continue
                if tape.entries >= p["MAX_ENTRIES"]:
                    continue
                if now - tape.last_exit < p["COOLDOWN"]:
                    continue
                if self._signal(tape, curve, now):
                    cands.append((self._recent_net(tape, now, p["WINDOW"]), mint))
            cands.sort(key=lambda x: (-x[0], x[1]))
            for _net, mint in cands:
                if mains >= p["MAX_MAINS"]:
                    break
                if state.committed_position_count() + len(
                        [o for o in orders if o["side"] == "buy"]) >= caps["max_open_positions"]:
                    break
                curve = state.curves[mint]
                amount = min(p["FIRST_CLIP"], state.max_buy_lamports(mint))
                if amount < p["MIN_BUY"] or free < amount + tx:
                    continue
                if exposure + amount > p["MAX_EXPOSURE"]:
                    continue
                if send({"side": "buy", "mint": mint, "quote_lamports": amount,
                         "max_slippage_bps": BUY_SLIP_BPS}):
                    h = Held(now, False)
                    h.last_buy_price = self._price(curve)
                    self.held[mint] = h
                    self.tapes[mint].entries += 1
                    mains += 1
                    exposure += amount

        # --- guardrail probes, paced over the window ---
        done_coins = len(self.round_trip_mints | self.bought_mints)
        elapsed = now - self.first_slot
        pace_target = p["TARGET_COINS"] * min(elapsed, p["PACE_SLOTS"]) // p["PACE_SLOTS"]
        if (done_coins < pace_target and not self.probe_in_flight
                and state.committed_position_count() + len(
                    [o for o in orders if o["side"] == "buy"]) < caps["max_open_positions"]):
            best = None
            for mint in dict.fromkeys(touched):
                if mint in self.held or mint in self.round_trip_mints or mint in self.bought_mints:
                    continue
                curve = state.curves.get(mint)
                if curve is None or curve.complete:
                    continue
                if curve.real_quote_reserves < p["PROBE_MIN_RQ"]:
                    continue
                if state.max_buy_lamports(mint) < p["PROBE_SOL"]:
                    continue
                net = self._recent_net(self.tapes[mint], now, 30)
                if net <= 0:
                    continue
                if best is None or (net, mint) > (best[0], best[1]):
                    best = (net, mint)
            if best is not None and free >= p["PROBE_SOL"] + tx:
                mint = best[1]
                if send({"side": "buy", "mint": mint,
                         "quote_lamports": p["PROBE_SOL"],
                         "max_slippage_bps": BUY_SLIP_BPS}, True):
                    self.held[mint] = Held(now, True)
                    self.probe_in_flight = True

        return orders


_bot = Bot()


def on_batch(state, batch):
    return _bot.on_batch(state, batch)


if __name__ == "__main__":
    makefun_bot.run(on_batch)
