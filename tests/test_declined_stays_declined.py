"""In the manual modes a "no" to a stock purchase or a sale holds for the whole run (D39a)."""

import collections

from tests.live_rig import robinhood  # noqa: F401

NAMES = {"AAA": 20, "BBB": 20, "CCC": 20, "DDD": 20}


def _run(rig, answer, extra=None, prices=None, scores=None, cash=400):
    positions, book = rig.usual_book()
    broker = rig.account(cash, positions | (extra or {}), book | NAMES | (prices or {}))
    asked = []

    def reply(question):
        asked.append(question.strip())
        return "y" if answer(question) else "n"

    rig.rebalance(rig.scores({s: {} for s in NAMES} | (scores or {})), reply)
    return asked, broker


def _per_name(asked, verb):
    return collections.Counter(
        q.rstrip("?").split(" of ")[1].split("?")[0] for q in asked if q.startswith(verb) and " of " in q
    )


LOSERS = {"extra": {"DROP": [3, 100], "GONE": [10, 100]}, "prices": {"DROP": 60, "GONE": 60}}


def test_a_no_is_not_asked_again_in_later_passes(robinhood):  # noqa: F811
    """GONE is sold, which pays for further passes. AAA and the sale of DROP are declined."""
    asked, broker = _run(
        robinhood, lambda q: "of AAA" not in q and "of DROP" not in q, **LOSERS
    )
    offers, sales = _per_name(asked, "Buy"), _per_name(asked, "Sell")
    assert offers["AAA"] == 1 and sales["DROP"] == 1, (offers, sales)
    assert not {"AAA", "DROP"} & {o[1] for o in broker.log()}
    assert ("sell", "GONE", 600.0) in broker.log()
    assert len({o[1] for o in broker.log()} & set(NAMES)) >= 2, "the others are still offered"


def test_the_next_run_asks_again(robinhood):  # noqa: F811
    for _ in range(2):
        asked, _b = _run(robinhood, lambda q: False, extra={"DROP": [3, 100]}, prices={"DROP": 60})
        assert _per_name(asked, "Sell")["DROP"] == 1


def test_a_declined_trim_does_not_silence_a_full_sale(robinhood):  # noqa: F811
    manager, asked = robinhood.manager(), []
    robinhood.patch.setattr(manager, "_confirm", lambda q: asked.append(q) or False)
    for prompt in ("Trim 1 shares of X?", "Trim 1 shares of X?", "Sell 3 shares of X?"):
        assert not manager._confirm_sale("X", prompt)
    assert len(asked) == 2


def test_automated_mode_asks_nothing_and_sells(robinhood):  # noqa: F811
    positions, book = robinhood.usual_book()
    broker = robinhood.account(0, positions | {"DROP": [3, 100]}, book | {"DROP": 60})
    robinhood.rebalance(robinhood.scores({"DROP": {}}))
    assert ("sell", "DROP", 180.0) in broker.log()
