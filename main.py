"""Paper-trading bot for the pump.fun six-hour sprint.

What the dev tape taught (v1 lost about 2 SOL): chasing a generic
momentum burst is too late. Two slots of latency plus roughly 2.5%
round-trip fees mean the visible burst is mostly the dump already.
The single shape with a positive tail was a graduation run in
progress -- real reserve crossing about 52 SOL in a straight line,
almost nothing in the curve a few hundred slots earlier, heavy net
inflow over the last ~120 slots, and a creator who has never sold.
Those curves are often mid-run toward graduation near 85 SOL, and
because curve price scales with the square of virtual reserve, the
52 -> 85 SOL leg is roughly a doubling. Slow grinds to the same
reserve, and crossings already past ~60 SOL, mostly dumped.

So this bot buys one fixed clip inside the crossing batch itself
(waiting for confirmation means buying after the jump) and never
pyramids: rugs gap through stops within a slot or two, so size
stays fixed and small, spread over at most four mains with one
position slot kept free for probes. Exits are mechanical: stop
loss, a staged take-profit into a spike, a wide trailing stop that
arms well into profit (to ride a graduation run), a creator-dump
exit, and a time stop. Only a net PnL above zero qualifies, so
equity is locked both ways: above +0.15 SOL no new mains open, and
below -0.18 SOL likewise, which caps drawdown far inside the 50%
guardrail.

Guardrail probes: the run needs round trips of at least 0.01 SOL
on at least 20 coins, and momentum trades alone may not reach 20
distinct mints in six hours. Pacing probes therefore buy 0.012 SOL
of a liquid curve with recent buy flow and sell as soon as the buy
lands, topping the distinct count up toward 26 spread over the
window. Each probe costs roughly the round-trip fee on 0.012 SOL:
cheap insurance.

Determinism: no clock, no randomness, no network, stdlib only.
Iteration follows insertion-ordered dicts fed by the batch stream
and every tie is broken by mint address, so two runs of the same
tape order identically.
"""

import os
import sys
from collections import deque

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "vendor"))

import makefun_bot  # noqa: E402

SOL = makefun_bot.LAMPORTS_PER_SOL

# Entry signal. Slots are roughly 0.4 seconds each.
WINDOW = 120  # tape window used for flow and price move
MIN_AGE = 100  # a coin must be this old (slots) before entry
MIN_RQ = 52 * SOL  # real-reserve band at entry, low edge
MAX_RQ = 62 * SOL  # real-reserve band at entry, high edge
MIN_NET = 5 * SOL  # net inflow required over the window
MIN_BUYS = 5  # buy trades required over the window
MIN_BUYERS = 6  # distinct buyers required over the window
MIN_UP = 0.0  # minimum price rise over the window
MAX_UP = 4.00  # rose more than 4x in one window: already too late
NEAR_HIGH = 0.85  # price must hold this share of the window high
MAX_BUYER_SHARE = 1.00  # single-wallet flow share cap
ACCEL = 0.0  # newer-half net must reach ACCEL * older-half net
FAST_LOOKBACK = 500  # reserve this many slots ago must be tiny
FAST_MAX_RQ_THEN = 20 * SOL  # straight-line run, not a slow grind
PROFIT_LOCK = 15 * SOL // 100  # no new mains above +0.15 SOL
LOSS_LOCK = -18 * SOL // 100  # no new mains below -0.18 SOL

# Sizing.
FIRST_CLIP = 20 * SOL // 100  # one fixed 0.20 SOL clip
ADD_CLIP = 0  # pyramiding disabled
MAX_STAKE = 20 * SOL // 100  # per-coin cap equals the clip
MIN_BUY = 10 * SOL // 100  # smallest main buy worth sending
MAX_MAINS = 4  # concurrent main positions
MAX_EXPOSURE = 12 * SOL // 10  # 1.2 SOL at cost across mains
BUY_SLIP_BPS = 1500  # buy slippage tolerance
SELL_SLIP_BPS = 10000  # a rejected exit is worse than a bad fill

# Exits.
STOP_LOSS = -0.22  # cut at -22%
TP1_AT = 0.80  # staged take-profit trigger, +80%
TP1_FRAC = 0.40  # fraction sold at the take-profit trigger
TRAIL_ARM = 0.35  # trailing stop arms at +35%
TRAIL_GIVEBACK = 0.18  # exit after giving back 18% from peak
MAX_HOLD = 2500  # time stop, in slots
COOLDOWN = 300  # slots before re-entering the same coin
MAX_ENTRIES = 1  # one main entry per coin, ever

# Guardrail probes.
PROBE_SOL = 12 * SOL // 1000  # 0.012 SOL, above the 0.01 bar
PROBE_MIN_RQ = 5 * SOL  # probe only liquid curves
TARGET_COINS = 26  # distinct round-trip coins to reach
PACE_SLOTS = 45000  # reach the target well inside six hours
ACTIVE_FROM = 0  # slot gate, used only by offline quarter tests


class Tape:
    """Per-mint history the signal reads."""

    __slots__ = (
        "created", "creator", "trades", "entries",
        "last_exit", "creator_sold", "rq_hist",
    )

    def __init__(self):
        self.created = None
        self.creator = None
        self.trades = deque()  # (slot, is_buy, sol, user, price)
        self.entries = 0
        self.last_exit = -10**12
        self.creator_sold = False
        self.rq_hist = deque()  # (slot, real_quote_reserves)


class Held:
    """Bookkeeping for one open position, main or probe."""

    __slots__ = (
        "opened", "invested", "peak_value", "last_buy_price",
        "exiting", "tp1_done", "is_probe",
    )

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
        merged = dict(globals())
        if params:
            merged.update(params)
        self.p = merged
        self.tapes = {}
        self.held = {}  # mint -> Held, mains and probes alike
        self.my_orders = {}  # client_id -> (side, mint, amt, probe)
        self.counter = 0
        self.first_slot = None
        self.round_trip_mints = set()  # bought >=0.01 and sold
        self.bought_mints = set()  # bought >=0.01, not yet sold
        self.probe_in_flight = False

    # -- small helpers -------------------------------------------------

    def _cid(self):
        self.counter += 1
        return "b%d" % self.counter

    def _tape(self, mint):
        tape = self.tapes.get(mint)
        if tape is None:
            tape = Tape()
            self.tapes[mint] = tape
        return tape

    @staticmethod
    def _price(curve):
        if curve.virtual_token_reserves <= 0:
            return 0.0
        return curve.virtual_quote_reserves / curve.virtual_token_reserves

    @staticmethod
    def _close_value(curve, tokens):
        """Lamports a full sell would roughly net now, fee deducted."""
        if tokens <= 0 or curve.virtual_token_reserves <= 0:
            return 0
        gross = (
            tokens * curve.virtual_quote_reserves
            // (curve.virtual_token_reserves + tokens)
        )
        return gross * 9875 // 10000

    def _signal(self, tape, curve, now):
        p = self.p
        reserve = curve.real_quote_reserves
        if reserve < p["MIN_RQ"] or reserve > p["MAX_RQ"]:
            return False
        if tape.created is None or now - tape.created < p["MIN_AGE"]:
            return False
        if tape.creator_sold:
            return False
        # Fast crossing only: the reserve was tiny a while ago.
        reserve_then = None
        for slot, rq_then in tape.rq_hist:
            if slot <= now - p["FAST_LOOKBACK"]:
                reserve_then = rq_then
            else:
                break
        if reserve_then is not None and reserve_then > p["FAST_MAX_RQ_THEN"]:
            return False
        if reserve_then is None and tape.created is None:
            return False
        window_start = now - p["WINDOW"]
        midpoint = now - p["WINDOW"] // 2
        buy_sol = 0
        sell_sol = 0
        buy_count = 0
        net_older = 0
        net_newer = 0
        start_price = -1.0
        window_high = 0.0
        last_price = 0.0
        flow_by_user = {}
        for slot, is_buy, sol, user, price in tape.trades:
            if slot <= window_start:
                start_price = price
                continue
            if start_price < 0:
                start_price = price
            signed = sol if is_buy else -sol
            if slot <= midpoint:
                net_older += signed
            else:
                net_newer += signed
            if is_buy:
                buy_sol += sol
                buy_count += 1
                flow_by_user[user] = flow_by_user.get(user, 0) + sol
            else:
                sell_sol += sol
            if price > window_high:
                window_high = price
            last_price = price
        if buy_count < p["MIN_BUYS"]:
            return False
        if len(flow_by_user) < p["MIN_BUYERS"]:
            return False
        if buy_sol - sell_sol < p["MIN_NET"]:
            return False
        if net_newer < p["ACCEL"] * max(net_older, 0):
            return False
        if start_price <= 0 or last_price <= 0:
            return False
        rise = last_price / start_price - 1.0
        if rise < p["MIN_UP"] or rise > p["MAX_UP"]:
            return False
        if last_price < p["NEAR_HIGH"] * window_high:
            return False
        if buy_sol > 0:
            biggest = max(flow_by_user.values())
            if biggest > p["MAX_BUYER_SHARE"] * buy_sol:
                return False
        return True

    def _recent_net(self, tape, now, window):
        cutoff = now - window
        total = 0
        for slot, is_buy, sol, _user, _price in tape.trades:
            if slot > cutoff:
                total += sol if is_buy else -sol
        return total

    def _ingest(self, state, batch, now):
        """Fold events into tapes; return mints touched by trades."""
        touched = []
        for event in batch["events"]:
            mint = event["mint"]
            tape = self._tape(mint)
            kind = event["event"]
            if kind == "CreateEvent":
                tape.created = event["slot"]
                tape.creator = event.get("creator") or event.get("user")
            elif kind == "TradeEvent":
                curve = state.curves.get(mint)
                price = self._price(curve) if curve is not None else 0.0
                is_buy = bool(event.get("is_buy"))
                sol = int(
                    event.get("quote_amount")
                    or event.get("sol_amount")
                    or 0
                )
                tape.trades.append(
                    (event["slot"], is_buy, sol, event.get("user", ""), price)
                )
                while tape.trades and tape.trades[0][0] < now - 3000:
                    tape.trades.popleft()
                if curve is not None:
                    tape.rq_hist.append(
                        (event["slot"], curve.real_quote_reserves)
                    )
                    while tape.rq_hist and tape.rq_hist[0][0] < now - 3000:
                        tape.rq_hist.popleft()
                if (
                    not is_buy
                    and tape.creator
                    and event.get("user") == tape.creator
                ):
                    tape.creator_sold = True
                touched.append(mint)
        return touched

    # -- main entry point ----------------------------------------------

    def on_batch(self, state, batch):
        p = self.p
        now = batch["slot"]
        if now < p["ACTIVE_FROM"]:
            # Warm-up: ingest tapes only, place no orders.
            self._ingest(state, batch, now)
            return []
        if self.first_slot is None:
            self.first_slot = now
        orders = []
        caps = state.hello["caps"]
        tx_fee = state.tx_fee_lamports()
        free = state.free_cash_lamports()

        # Fold fills: round trips, invested amounts, rejected exits.
        for fill in batch["fills"]:
            info = self.my_orders.pop(fill["client_id"], None)
            if info is None:
                continue
            side, mint, lamports, is_probe = info
            if fill["status"] == "filled":
                if side == "buy":
                    if lamports >= SOL // 100:
                        self.bought_mints.add(mint)
                    held = self.held.get(mint)
                    if held is not None:
                        held.invested += int(fill["quote_lamports"])
                else:
                    if mint in self.bought_mints:
                        self.round_trip_mints.add(mint)
                        self.bought_mints.discard(mint)
                    if is_probe:
                        self.probe_in_flight = False
            else:  # rejected or failed: allow a retry
                held = self.held.get(mint)
                if held is not None and side == "sell":
                    held.exiting = False
                if is_probe and side == "buy":
                    self.probe_in_flight = False
                    self.held.pop(mint, None)

        touched = self._ingest(state, batch, now)

        # Drop held entries the account no longer holds.
        for mint in list(self.held):
            still_pending = any(
                pending.order["mint"] == mint
                for pending in state.pending.values()
            )
            if mint not in state.positions and not still_pending:
                held = self.held.pop(mint)
                tape = self.tapes.get(mint)
                if tape is not None and not held.is_probe:
                    tape.last_exit = now
                if held.is_probe:
                    self.probe_in_flight = False

        def send(order, is_probe=False):
            nonlocal free
            if len(orders) >= caps["max_orders_per_batch"]:
                return False
            client_id = self._cid()
            order["client_id"] = client_id
            amount = order.get("quote_lamports", 0)
            self.my_orders[client_id] = (
                order["side"], order["mint"], amount, is_probe,
            )
            orders.append(order)
            free -= tx_fee + (amount if order["side"] == "buy" else 0)
            return True

        def has_pending(mint):
            return any(
                pending.order["mint"] == mint
                for pending in state.pending.values()
            )

        # Exits first, before any new risk is taken.
        for mint in sorted(self.held):
            held = self.held[mint]
            position = state.positions.get(mint)
            curve = state.curves.get(mint)
            if position is None or curve is None:
                continue
            if curve.complete or held.exiting or has_pending(mint):
                continue
            value = self._close_value(curve, position.token_amount)
            if value > held.peak_value:
                held.peak_value = value
            cost = max(held.invested, position.cost_lamports, 1)
            gain = value / cost - 1.0
            tape = self.tapes.get(mint)
            reason = None
            if held.is_probe:
                reason = "probe"
            elif gain <= p["STOP_LOSS"]:
                reason = "stop"
            elif tape is not None and tape.creator_sold:
                reason = "creator"
            elif (
                gain >= p["TRAIL_ARM"]
                and value <= held.peak_value * (1 - p["TRAIL_GIVEBACK"])
            ):
                reason = "trail"
            elif now - held.opened >= p["MAX_HOLD"] and gain < 0.25:
                reason = "time"
            if reason:
                sell_all = {
                    "side": "sell",
                    "mint": mint,
                    "token_amount": position.token_amount,
                    "max_slippage_bps": SELL_SLIP_BPS,
                }
                if send(sell_all, held.is_probe):
                    held.exiting = True
                continue
            # Staged take-profit: bank part of a spike, let rest ride.
            if not held.tp1_done and gain >= p["TP1_AT"]:
                keep_pct = 100 - int(p["TP1_FRAC"] * 100)
                part = position.token_amount * int(p["TP1_FRAC"] * 100) // 100
                if part > 0 and send({
                    "side": "sell",
                    "mint": mint,
                    "token_amount": part,
                    "max_slippage_bps": SELL_SLIP_BPS,
                }):
                    held.tp1_done = True
                    held.invested = held.invested * keep_pct // 100
                    held.peak_value = value * keep_pct // 100

        # Pyramid adds into strength (disabled while ADD_CLIP is 0,
        # because the amount then falls under MIN_BUY).
        exposure = sum(
            held.invested
            for held in self.held.values()
            if not held.is_probe
        )
        for mint in sorted(self.held):
            held = self.held[mint]
            if held.is_probe or held.exiting:
                continue
            if held.invested >= p["MAX_STAKE"]:
                continue
            position = state.positions.get(mint)
            curve = state.curves.get(mint)
            tape = self.tapes.get(mint)
            if position is None or curve is None or tape is None:
                continue
            if curve.complete or has_pending(mint):
                continue
            price = self._price(curve)
            if price < held.last_buy_price * 1.03:
                continue
            if self._recent_net(tape, now, p["WINDOW"]) <= 0:
                continue
            value = self._close_value(curve, position.token_amount)
            if value < held.invested:  # only add while in profit
                continue
            amount = min(
                p["ADD_CLIP"],
                p["MAX_STAKE"] - held.invested,
                state.max_buy_lamports(mint),
            )
            if amount < p["MIN_BUY"] or free < amount + tx_fee:
                continue
            if exposure + amount > p["MAX_EXPOSURE"]:
                continue
            if send({
                "side": "buy",
                "mint": mint,
                "quote_lamports": amount,
                "max_slippage_bps": BUY_SLIP_BPS,
            }):
                held.last_buy_price = price
                exposure += amount

        # New main entries, strongest burst first: net flow
        # descending, mint address ascending as the tie-break.
        mains = sum(1 for held in self.held.values() if not held.is_probe)
        equity = state.cash - int(state.hello["capital"]["lamports"])
        for mint, position in state.positions.items():
            curve = state.curves.get(mint)
            if curve is not None:
                equity += self._close_value(curve, position.token_amount)
        locked = equity >= p["PROFIT_LOCK"] or equity <= p["LOSS_LOCK"]
        if not locked and mains < p["MAX_MAINS"]:
            if exposure < p["MAX_EXPOSURE"]:
                candidates = []
                for mint in dict.fromkeys(touched):
                    if mint in self.held or mint in state.positions:
                        continue
                    if has_pending(mint):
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
                        net = self._recent_net(tape, now, p["WINDOW"])
                        candidates.append((net, mint))
                candidates.sort(key=lambda item: (-item[0], item[1]))
                for _net, mint in candidates:
                    if mains >= p["MAX_MAINS"]:
                        break
                    committed = state.committed_position_count()
                    buys_sent = len(
                        [o for o in orders if o["side"] == "buy"]
                    )
                    if committed + buys_sent >= caps["max_open_positions"]:
                        break
                    curve = state.curves[mint]
                    amount = min(
                        p["FIRST_CLIP"], state.max_buy_lamports(mint)
                    )
                    if amount < p["MIN_BUY"] or free < amount + tx_fee:
                        continue
                    if exposure + amount > p["MAX_EXPOSURE"]:
                        continue
                    if send({
                        "side": "buy",
                        "mint": mint,
                        "quote_lamports": amount,
                        "max_slippage_bps": BUY_SLIP_BPS,
                    }):
                        held = Held(now, False)
                        held.last_buy_price = self._price(curve)
                        self.held[mint] = held
                        self.tapes[mint].entries += 1
                        mains += 1
                        exposure += amount

        # Guardrail probes, paced across the window.
        done_coins = len(self.round_trip_mints | self.bought_mints)
        elapsed = now - self.first_slot
        pace_target = (
            p["TARGET_COINS"]
            * min(elapsed, p["PACE_SLOTS"])
            // p["PACE_SLOTS"]
        )
        committed = state.committed_position_count()
        buys_sent = len([o for o in orders if o["side"] == "buy"])
        if (
            done_coins < pace_target
            and not self.probe_in_flight
            and committed + buys_sent < caps["max_open_positions"]
        ):
            best = None
            for mint in dict.fromkeys(touched):
                if mint in self.held:
                    continue
                if mint in self.round_trip_mints:
                    continue
                if mint in self.bought_mints:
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
            if best is not None and free >= p["PROBE_SOL"] + tx_fee:
                mint = best[1]
                if send({
                    "side": "buy",
                    "mint": mint,
                    "quote_lamports": p["PROBE_SOL"],
                    "max_slippage_bps": BUY_SLIP_BPS,
                }, True):
                    self.held[mint] = Held(now, True)
                    self.probe_in_flight = True

        return orders


_bot = Bot()


def on_batch(state, batch):
    return _bot.on_batch(state, batch)


if __name__ == "__main__":
    makefun_bot.run(on_batch)
