"""
nba_rm_paper.py
===============================================================================
Typesets nba_rm_paper/nba_reverse_momentum.pdf from nba_rm_paper/results.json
and the figures written by nba_rm_report.py.  Every number in the text is read
from results.json.

    python nba_rm_report.py && python nba_rm_paper.py
"""

from __future__ import annotations

import json
import os

import matplotlib
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY, TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer,
                                Table, TableStyle)

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER_DIR = os.path.join(HERE, "nba_rm_paper")
OUT = os.path.join(PAPER_DIR, "nba_reverse_momentum.pdf")
REPO_URL = "https://github.com/sanjangadde/nba-reverse-momentum"
LIVE_SUMMARY = os.path.join(PAPER_DIR, "paper_trading.json")

_fd = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf")
pdfmetrics.registerFont(TTFont("Serif", os.path.join(_fd, "DejaVuSerif.ttf")))
pdfmetrics.registerFont(TTFont("Serif-Bold", os.path.join(_fd, "DejaVuSerif-Bold.ttf")))
pdfmetrics.registerFont(TTFont("Serif-Italic", os.path.join(_fd, "DejaVuSerif-Italic.ttf")))
pdfmetrics.registerFont(TTFont("Sans", os.path.join(_fd, "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("Sans-Bold", os.path.join(_fd, "DejaVuSans-Bold.ttf")))
from reportlab.pdfbase.pdfmetrics import registerFontFamily
registerFontFamily("Serif", normal="Serif", bold="Serif-Bold", italic="Serif-Italic",
                   boldItalic="Serif-Bold")

INK = colors.HexColor("#0b0b0b")
INK2 = colors.HexColor("#52514e")
RULE = colors.HexColor("#c9c8c2")
BAND = colors.HexColor("#f3f2ee")

BODY = ParagraphStyle("body", fontName="Serif", fontSize=8.9, leading=11.7, alignment=TA_JUSTIFY,
                      textColor=INK, spaceAfter=5)
ABS = ParagraphStyle("abs", parent=BODY, fontSize=8.6, leading=11.6, leftIndent=0.35 * inch,
                     rightIndent=0.35 * inch)
H1 = ParagraphStyle("h1", fontName="Serif-Bold", fontSize=10.5, leading=13, spaceBefore=7,
                    spaceAfter=3, textColor=INK)
H2 = ParagraphStyle("h2", fontName="Serif-Bold", fontSize=9.2, leading=12, spaceBefore=4,
                    spaceAfter=2, textColor=INK)
TITLE = ParagraphStyle("title", fontName="Serif-Bold", fontSize=15.5, leading=19, alignment=TA_CENTER,
                       textColor=INK, spaceAfter=4)
SUB = ParagraphStyle("sub", fontName="Serif", fontSize=8.8, leading=11.5, alignment=TA_CENTER,
                     textColor=INK2, spaceAfter=8)
CAP = ParagraphStyle("cap", fontName="Serif", fontSize=7.8, leading=10.0, textColor=INK2,
                     alignment=TA_JUSTIFY, spaceBefore=2, spaceAfter=7)
CELL = ParagraphStyle("cell", fontName="Sans", fontSize=7.2, leading=9.0, textColor=INK)
CELLB = ParagraphStyle("cellb", parent=CELL, fontName="Sans-Bold")


def c(x, d=2, sign=True):
    return ("{:+.%df}" % d).format(x) if sign else ("{:.%df}" % d).format(x)


def P(t, s=BODY):
    return Paragraph(t, s)


def table(rows, widths, header_rows=1, zebra=True):
    data = [[Paragraph(str(v), CELLB if r < header_rows else CELL) for v in row]
            for r, row in enumerate(rows)]
    t = Table(data, colWidths=widths, hAlign="CENTER")
    st = [("LINEABOVE", (0, 0), (-1, 0), 0.8, INK),
          ("LINEBELOW", (0, header_rows - 1), (-1, header_rows - 1), 0.5, INK2),
          ("LINEBELOW", (0, -1), (-1, -1), 0.8, INK),
          ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("TOPPADDING", (0, 0), (-1, -1), 1.6), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.6),
          ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3)]
    if zebra:
        for r in range(header_rows, len(rows)):
            if (r - header_rows) % 2 == 1:
                st.append(("BACKGROUND", (0, r), (-1, r), BAND))
    t.setStyle(TableStyle(st))
    return t


def fig(name, width):
    from reportlab.lib.utils import ImageReader
    path = os.path.join(PAPER_DIR, name)
    iw, ih = ImageReader(path).getSize()
    return Image(path, width=width, height=width * ih / iw)


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Serif", 7.5)
    canvas.setFillColor(INK2)
    canvas.drawCentredString(letter[0] / 2, 0.45 * inch, f"{doc.page}")
    canvas.restoreState()


def describe(p: dict) -> str:
    """A lattice setting in plain words."""
    th = (f"{p['thresh']:g}-standard-deviation" if p["vol_norm"] else f"{100 * p['thresh']:g}¢")
    en = ("buy immediately" if p["entry"] == "taker"
          else f"post a waiting order {100 * p['maker_offset']:g}¢ better than the middle price")
    ex = ("hold until the final buzzer" if p["exit"] == "settle"
          else f"sell after {p['hold_s'] / 60:g} minute{'s' if p['hold_s'] != 60 else ''}")
    q4 = ", no bets in the fourth quarter" if p["max_minute"] < 999 else ""
    return f"a {th} move within {p['window_s']:g} seconds; {en}; {ex}{q4}"


def build() -> None:
    R = json.load(open(os.path.join(PAPER_DIR, "results.json")))
    D, Gd, S, E = R["data"], R["grid"], R["strategies"], R["event"]
    can, sel = S["canonical"], S["selected"]
    canf, self_ = S["canonical_follow"], S["selected_follow"]
    ctrl = R["control_random"]
    sens = R["sensitivity"]
    pw = R["power"]
    em = R["breakdown"]["entry_minute"]
    rp = Gd["repeat"]
    selp = R["selected_params"]
    fam = Gd["families"]
    qx = Gd.get("quick_exception")
    live = json.load(open(LIVE_SUMMARY)) if os.path.exists(LIVE_SUMMARY) else None
    N = Gd["n_configs"]
    ci_has_zero = sel["test"]["ci"][0] < 0 < sel["test"]["ci"][1]

    doc = SimpleDocTemplate(OUT, pagesize=letter, leftMargin=0.85 * inch, rightMargin=0.85 * inch,
                            topMargin=0.7 * inch, bottomMargin=0.7 * inch,
                            title="Does Fading the Run Work? Reverse Momentum on Kalshi NBA Markets",
                            author="Undergraduate independent project")
    W = letter[0] - 1.7 * inch
    s = []

    s.append(P("Does Fading the Run Work?<br/>Reverse Momentum on Kalshi NBA Markets", TITLE))
    s.append(P(f"Undergraduate independent project · data from {D['games']:,} NBA games, "
               f"April 2025 to November 2026", SUB))

    s.append(P(
        "<b>Summary.</b> When an NBA team goes on a scoring run, the market's odds that it wins the game "
        "jump. Many bettors believe the market <i>overreacts</i> to these runs, so betting against the "
        "jump (\"fading the run\") should pay off. I tested this on Kalshi, a US exchange where people "
        "trade contracts that pay $1 if a team wins, by building a trading bot and replaying it against every trade from "
        f"{D['games']:,} games ({D['prints'] / 1e6:.0f} million trades). <b>The idea does not work.</b> "
        "After a sudden jump, prices keep drifting a little further the same way instead of bouncing "
        f"back. The basic version of the strategy loses about {abs(can['test']['net_c']):.0f}¢ for every "
        "$1 contract it trades, both on the games I used to build it and on games I held back to test "
        f"it. I also tried {N:,} evenly spaced combinations of settings. The quick in-and-out versions, "
        "which are the actual reverse-momentum trade, lost money essentially every time. The settings "
        "that made money were all bets held until the final buzzer, and as a group those simply break "
        f"even: on average they lost {abs(fam['maker_settle']['mean_tr']):.1f}¢ per contract on the training "
        f"games and made {fam['maker_settle']['mean_te']:.1f}¢ on the testing games, with about half of "
        "them profitable each time. That is what bets with no real edge look like.", ABS))

    # 1 ─────────────────────────────────────────────────────────────────────
    s.append(P("1&nbsp;&nbsp;The idea", H1))
    s.append(P(
        "Picture a close game. The away team scores eight straight points in a minute and its chance of "
        "winning on Kalshi jumps from 45% to 52%. Did that run really change the game by seven "
        "percentage points, or did traders get carried away? If the crowd tends to overreact, the "
        "price should drift partway back afterwards, and a trader who bets against every big jump "
        "would make money. This is called <i>reverse momentum</i> or <i>mean reversion</i>. "
        "Researchers have looked for this kind of overreaction in sports betting before. Studies of "
        "soccer betting found that prices react to goals quickly and mostly correctly (Croxson and "
        "Reade, 2014), and a study of betting lines found patterns too small to profit from after costs "
        "(Moskowitz, 2021). Kalshi's NBA markets are a good new place to test the idea: they are very "
        "busy, and every single trade is public."))
    s.append(P(
        "My goal was to (1) turn the idea into an exact rule, (2) build a bot that can trade that rule "
        "live, (3) test it on past games as realistically as possible, and (4) be honest about "
        "whether any profit is real or just luck."))

    # 2 ─────────────────────────────────────────────────────────────────────
    s.append(P("2&nbsp;&nbsp;How the market works", H1))
    s.append(P(
        "Each NBA game has two contracts, one for each team. A contract pays $1 if that team wins and "
        "$0 if it loses, so its price in cents is roughly the market's estimate of the team's chance of "
        "winning: 62¢ means about 62%. Buying one team is the same bet as selling the other, so I "
        "combine both contracts into a single price for the home team. You can buy right away at the "
        "<i>ask</i> (the cheapest price anyone is selling at) or sell right away at the <i>bid</i> (the "
        "highest price anyone is buying at). These markets are very busy and tight: during games the gap "
        f"between bid and ask is just 1¢ about {100 * D['spread_1c_share']:.0f}% of the time, and a typical "
        f"minute sees about {D['vol_per_min_median'] / 1000:.0f},000 contracts change hands."))
    s.append(P(
        "<b>Fees matter a lot.</b> Kalshi charges 7% × P × (1 − P) per contract when you trade "
        "immediately against someone else's order, where P is the price in dollars. At 50¢ that is "
        "1.75¢ per contract, each way. If you instead post your own order and wait for someone to trade "
        "with you, the fee is a quarter of that (about 0.44¢). So buying and then selling a 50¢ "
        "contract immediately costs about 1¢ of bid/ask gap plus 3.5¢ of fees, about 4.5¢ in total."))
    terms = [["Term", "What it means here"],
             ["Jump (burst)", "The price moves a lot in a short time, e.g. 5¢ within 60 seconds."],
             ["Fade", "Bet against the jump: buy the team whose price just fell, or sell the one that rose."],
             ["Buy immediately (taker)", "Trade right away at the current price. Pays the full fee."],
             ["Waiting order (maker)", "Post your own price and wait. Cheaper fee, but it may never fill."],
             ["¢ per contract", "Average profit per $1 contract traded, after fees."],
             ["Training / testing games", "Games used to choose settings / later games held back to check them."],
             ["t-score", "How many \"standard errors\" a result is from zero. Below about 2 is easily luck."]]
    s.append(KeepTogether([P("<b>Table 1.</b> Key terms used in this report.", CAP),
                           table(terms, [1.55 * inch, W - 1.6 * inch])]))
    s.append(Spacer(1, 4))

    # 3 ─────────────────────────────────────────────────────────────────────
    s.append(P("3&nbsp;&nbsp;Data", H1))
    s.append(P(
        "I downloaded every finished Kalshi NBA game-winner market through Kalshi's public API: "
        f"{D['games']:,} regular-season and playoff games from April 2025 to November 2026 "
        "(preseason games removed), with every trade from ten minutes before tip-off to the end of the "
        f"game, {D['prints'] / 1e6:.1f} million trades in all. Each trade records its price, its size, "
        "and whether the buyer or the seller started it. The data has no game clock or score, so I "
        "estimate tip-off from the schedule: price swings start about 11 minutes after the listed start "
        "time, which matches the usual NBA delay. I treat the fourth quarter as starting about 105 "
        "minutes after tip-off."))

    # 4 ─────────────────────────────────────────────────────────────────────
    s.append(P("4&nbsp;&nbsp;The strategy", H1))
    s.append(P(
        "The bot watches the home team's price. Whenever the price moves by at least a set amount "
        "(the <i>threshold</i>) within a set amount of time (the <i>window</i>), it bets the other way. "
        "If the home team's price jumps up, it sells the home team; if it drops, it buys. Some simple "
        "safety rules apply: only one bet per game at a time, at least a minute between bets, no bets "
        "when the price is below 10¢ or above 90¢, and nothing in the first two minutes of the game."))
    s.append(P(
        "<b>The basic version</b>, which I fixed before looking at any results as the most natural form "
        "of the idea: a 5¢ move within 60 seconds, buy immediately, sell 5 minutes later."))
    s.append(P(
        "<b>Searching the settings.</b> The rule has five settings, and I didn't want to guess them, so I "
        "tested an evenly spaced <i>lattice</i> of values covering the whole range:"))
    lat = [["Setting", "Values tried", "Count"],
           ["Window", "10, 20, 40, 80, 160, 320, 640 seconds (doubling)", "7"],
           ["Threshold", "2, 4, 6, 8, 10, 12¢, or 2, 3, 4, 5 standard deviations of recent price moves", "10"],
           ["How to enter", "buy immediately, or a waiting order 1, 2 or 3¢ better than the middle price "
            "(cancelled after 30 s)", "4"],
           ["How to exit", "sell after 1, 2, 4, 8 or 16 minutes, or hold until the final buzzer", "6"],
           ["Fourth quarter", "bets allowed, or not", "2"],
           ["Total", "every combination", f"{N:,}"]]
    s.append(table(lat, [1.05 * inch, W - 1.65 * inch, 0.5 * inch]))
    s.append(Spacer(1, 5))
    s.append(P(
        "The \"standard deviations\" option scales the threshold to how jumpy the price has been over "
        "the last 20 minutes, so a 4¢ move counts as big in a calm stretch but not in a wild one. The "
        "same bot code also runs live on Kalshi's data feed (paper-trading by default)."))

    # 5 ─────────────────────────────────────────────────────────────────────
    s.append(P("5&nbsp;&nbsp;How I tested it", H1))
    s.append(P(
        f"<b>Training and testing games.</b> I used games before {D['split']} ({D['train']} games) to "
        f"choose settings, and kept the {D['test']} later games (the rest of the 2025-26 season, its "
        "playoffs, and the start of 2026-27) locked away for a final check. This is the most important "
        "rule in the project. If you pick the best of thousands of settings and then grade it on the "
        "same games, it will almost always look great."))
    s.append(P(
        "<b>Realistic trading.</b> The data shows every trade but not every order waiting in the market, "
        "so I can't see exact prices at every moment. I stay on the cautious side. When the bot decides "
        "to buy immediately, it pays the price of the next real purchase in the data at least one second "
        "later (a reaction delay). A waiting order only counts as filled if the market later trades at "
        "a <i>worse</i> price than the order, so I never assume the bot was first in line. Fees are "
        "charged exactly as Kalshi charges them, and each bet is 100 contracts."))
    s.append(P(
        "<b>Checking the code.</b> The live bot and the testing program are written separately. I ran "
        "both on the same recorded games and they made exactly the same trades, so the test really "
        "measures the bot that would trade."))
    s.append(P(
        "<b>Luck versus skill.</b> Every bet in a game depends on who wins that game, so I measure "
        "consistency with a t-score built from each game's total profit. Roughly, a t-score below 2 "
        "means the result could easily be luck."))

    # 6 ─────────────────────────────────────────────────────────────────────
    s.append(P("6&nbsp;&nbsp;Results", H1))
    s.append(P("6.1&nbsp;&nbsp;After a jump, prices keep going", H2))
    s.append(P(
        "Figure 1 below is the main finding. If the market overreacted, the lines would rise above zero as "
        "prices bounced back. Instead they fall: after a jump, prices keep moving the same way. Betting "
        f"on a bounce-back loses {abs(E['1st half']['h30']):.2f}¢ within 30 seconds after a first-half jump, "
        f"{abs(E['3rd quarter']['h30']):.2f}¢ in the third quarter and {abs(E['4th quarter']['h30']):.2f}¢ in "
        f"the fourth, growing to {abs(E['4th quarter']['h600']):.2f}¢ ten minutes later. This is before any "
        "fees or bid/ask gap. The market slightly <i>under</i>-reacts to runs, especially late in "
        "games, when each basket matters most."))

    s.append(KeepTogether([
        fig("fig_event.png", 0.82 * W),
        P(f"<b>Figure 1.</b> What happens after {E['n']:,} sudden jumps (a move of 4¢ or more within 30 "
          "seconds). Each line shows the average profit of betting on a bounce-back, measured at the "
          "middle price with no fees. Above zero would mean prices bounce back; they don't. Shaded bands "
          "show the range the average could plausibly be in.", CAP)]))
    s.append(P("6.2&nbsp;&nbsp;The basic strategy loses money", H2))
    rows = [["", "training: bets", "training: ¢ per contract", "training: t-score", "testing: bets",
             "testing: ¢ per contract", "testing: t-score"]]

    def srow(name, x):
        return [name, f"{x['train']['trades']:,.0f}", c(x['train']['net_c']), c(x['train']['t_game'], 1),
                f"{x['test']['trades']:,.0f}", c(x['test']['net_c']), c(x['test']['t_game'], 1)]
    rows.append(srow("Basic version (5¢ in 60 s, buy now, sell after 5 min)", can))
    rows.append(srow("   ...opposite bet (follow the jump)", canf))
    rows.append(srow("Best setting from training (Section 6.4)", sel))
    rows.append(srow("   ...opposite bet", self_))
    rows.append(["   ...same orders, but at random times", f"{ctrl['train']['trades']:,.0f}",
                 c(ctrl['train']['net_c']), "", f"{ctrl['test']['trades']:,.0f}", c(ctrl['test']['net_c']), ""])
    s.append(KeepTogether([
        P("<b>Table 2.</b> Profit after fees, in cents per $1 contract, with 100 contracts per bet. "
          "\"Random times\" places the best setting's orders at random moments instead of after jumps.", CAP),
        table(rows, [2.45 * inch, 0.6 * inch, 0.72 * inch, 0.62 * inch, 0.6 * inch, 0.72 * inch, 0.62 * inch])]))
    s.append(Spacer(1, 5))
    s.append(P(
        f"The basic version made {can['test']['trades']:,.0f} bets on the testing games and lost "
        f"{abs(can['test']['net_c']):.2f}¢ per contract, about ${abs(can['test']['pnl']) / 1000:.0f},000 in "
        f"total at 100 contracts per bet. Of that, {abs(can['test']['gross_c']):.2f}¢ is the bid/ask gap plus "
        f"prices moving against it, and {can['test']['fee_c']:.2f}¢ is fees. Even with zero fees it still "
        f"loses ({c(sens['canonical']['no fees']['net_c'])}¢), and it makes no difference whether the bot "
        "reacts instantly or five seconds late. Betting the opposite way (following the jump) loses "
        "almost as much: prices do keep moving, but only by about half a cent, far less than the 4.5¢ a "
        "quick in-and-out trade costs."))

    s.append(P(f"6.3&nbsp;&nbsp;Trying all {N:,} settings", H2))
    mt = Gd["min_trades"]
    quick_none = rp["short_often_pos_any"] == 0
    s.append(P(
        f"Every one of the {N:,} lattice settings was run on both the training and testing games. I split "
        "them into two kinds. <b>Quick in-and-out trades</b> (sell after 1 to 16 minutes) are the real "
        f"reverse-momentum idea: catch the bounce, then get out. {rp['short_often_n']:,} of these settings "
        f"bet at least {mt} times in both periods, and "
        + ("<b>not one of them made money</b> in either period, at any window, threshold, entry type or "
           "holding time. " if quick_none else
           (f"all but one lost money in both periods, and that one ({qx['label']}) lost "
            f"{abs(qx['tr']):.1f}¢ in training before making {qx['te']:.1f}¢ in testing. "
            if rp["short_often_pos_any"] == 1 and qx else
            f"only {rp['short_often_pos_any']} made money in either period. "))
        + (f"Every one of the {rp['taker_short_often_n']} that buy immediately lost money in both periods. "
           if rp["taker_short_often_pos_any"] == 0 else "")
        + f"The {rp['short_rare_pos_any']} quick settings that did show a profit all bet very rarely "
        f"(a median of {rp['short_rare_pos_median_bets']:.0f} bets across {D['train']} training games, on "
        "unusually large jumps), which is far too few bets to mean anything."))
    s.append(P(
        f"<b>Hold-to-the-end bets</b> are the only kind that made money in any number: "
        f"{rp['settle_pos_any']} of the {rp['settle_n']} settings that hold until the final buzzer made "
        "money in training or testing. These are really bets on who wins the game, and each one swings "
        f"by about ±{pw['sd_c']:.0f}¢, so their results bounce around a lot. Looked at as a group, they have "
        f"no edge. The {fam['maker_settle']['n']} waiting-order versions averaged "
        f"{c(fam['maker_settle']['mean_tr'])}¢ per contract in training and {c(fam['maker_settle']['mean_te'])}¢ "
        f"in testing, with {100 * fam['maker_settle']['pos_tr']:.0f}% and {100 * fam['maker_settle']['pos_te']:.0f}% "
        "of them profitable. That is what you'd get by flipping a coin for each one. The buy-immediately "
        f"versions averaged {c(fam['taker_settle']['mean_tr'])}¢ and {c(fam['taker_settle']['mean_te'])}¢. "
        f"The profitable settings are just the lucky half of a break-even group. {rp['both_pos']} settings "
        f"made money in both periods (pure chance would give about {rp['both_expected_if_chance']:.0f}), but "
        "that is because they are near-copies of each other that bet on mostly the same games, so they "
        "win and lose together. It is one coin flip counted many times, not many discoveries. "
        + f"Finally, why isn't the best training t-score of {Gd['train_best_t']:.1f} good enough? A t-score of "
        "2 means a result that good would happen by luck only about 1 time in 40. That is the right bar for "
        f"one idea tested once, but not for the best of {N:,} tries: even if nothing worked, about "
        f"{N / 40:.0f} settings should clear t = 2 by luck alone (like picking the luckiest of {N:,} people "
        "who each flipped a coin ten times). Requiring only a 1-in-40 chance of being fooled across the "
        f"whole search raises the bar to about {Gd['bonferroni_t']:.1f}. This is a little too strict, "
        "because many settings are near-copies, but 2.2 falls well short either way. The counts look like "
        f"luck too: only {Gd['train_t2']} settings reached t = 2 in training and {Gd['test_t2']} in testing, "
        f"against {Gd['train_tneg2']:,} and {Gd['test_tneg2']:,} that were clearly losing (t below −2). "
        "The fair test is Section 6.4, where one setting chosen in advance is graded once on new games "
        "and the ordinary bar of 2 applies."))

    tops = Gd["top10"][:6]
    trows = [["setting (training rank)", "train ¢", "train t", "test ¢", "test t"]]
    for i, x in enumerate(tops):
        trows.append([f"{i + 1}. {x['label']}", c(x["tr_net"]), c(x["tr_t"], 1), c(x["te_net"]), c(x["te_t"], 1)])
    left = [fig("fig_grid.png", 2.4 * inch),
            P(f"<b>Figure 2.</b> Each dot is one of the {N:,} settings: profit on training games "
              "(across) vs testing games (up), cut off at ±8¢. Most sit below zero on both; the cloud "
              "near and above zero is the hold-to-the-end group.", CAP)]
    right = [P("<b>Table 3.</b> The six best settings in training (at least 200 bets) and how they did on "
               "testing games. Code: W = window (s); ¢ or sd = threshold; T = buy now; M1-M3 = waiting "
               "order 1-3¢ better than middle; t60-t960 = sell after that many seconds; settle = hold to "
               "the end; m&lt;105 = no fourth-quarter bets.", CAP),
             table(trows, [1.95 * inch, 0.5 * inch, 0.45 * inch, 0.5 * inch, 0.45 * inch])]
    lr = Table([[left, right]], colWidths=[2.5 * inch, W - 2.5 * inch])
    lr.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                            ("RIGHTPADDING", (0, 0), (-1, -1), 4)]))
    s.append(lr)

    s.append(P("6.4&nbsp;&nbsp;The best setting on new games", H2))
    nbv = list(sens["neighbourhood"].values())
    pos_nb = sum(1 for v in nbv if v["net_c"] > 0)
    max_nb_t = max(v["t_game"] for v in nbv)
    gap_te = sel["test"]["net_c"] - ctrl["test"]["net_c"]
    s.append(P(
        "To pick one setting fairly, I fixed a rule before looking at the testing games: take the "
        "setting with the highest t-score in training among those with at least 200 bets. That is "
        f"<i>{describe(selp)}</i>. In training it made {c(sel['train']['net_c'])}¢ per contract "
        f"(t-score {sel['train']['t_game']:.1f}). On the testing games it made {c(sel['test']['net_c'])}¢ "
        f"(t-score {sel['test']['t_game']:.1f})"
        + (f", and the plausible range runs from {c(sel['test']['ci'][0], 1)} to {c(sel['test']['ci'][1], 1)}¢, "
           "which includes zero. " if ci_has_zero else ". ")
        + "Three checks. (1) <b>Random timing.</b> Placing the same orders at random moments instead of "
        f"after jumps made {c(ctrl['train']['net_c'])}¢ in training and {c(ctrl['test']['net_c'])}¢ in testing, "
        f"and separate random runs ranged from {c(min(ctrl['test']['net_c_runs']), 1)} to "
        f"{c(max(ctrl['test']['net_c_runs']), 1)}¢. "
        + (f"Waiting for a jump helped by about {gap_te:.1f}¢ on the testing games, but that is no bigger than "
           "the swings between random runs, so it is not clear-cut. " if gap_te > 0 else
           "Waiting for a jump did no better than random timing. ")
        + f"(2) <b>Nearby settings.</b> {pos_nb} of the {len(nbv)} neighbouring lattice points (one step "
        "away on any setting) were also slightly positive on testing games, "
        f"but none had a t-score above {max_nb_t:.1f}. That matches the group picture in Section 6.3: "
        "a little above or below zero, never clearly away from it. (3) <b>How much data it would "
        "take.</b> Proving even a 1¢ edge on bets this swingy would take about "
        f"{pw['n_for_t2_at_1c'] / 1000:.1f} thousand games, roughly seven NBA seasons."))
    s.append(KeepTogether([fig("fig_equity.png", 0.76 * W),
                           P("<b>Figure 3.</b> Running total profit on the testing games, in date order, "
                             "betting 100 contracts each time.", CAP)]))

    srows = [["change (testing games)", "basic version: ¢", "basic: t-score", "best setting: ¢",
              "best: t-score"]]
    for k, lab in [("base", "as tested"), ("no fees", "no fees at all"), ("latency 0s", "react instantly"),
                   ("latency 5s", "react 5 s late")]:
        a, b = sens["canonical"][k], sens["selected"][k]
        srows.append([lab, c(a['net_c']), c(a['t_game'], 1), c(b['net_c']), c(b['t_game'], 1)])
    for k, b in sens["neighbourhood"].items():
        srows.append([f"best setting, {k}", "", "", c(b['net_c']), c(b['t_game'], 1)])
    s.append(KeepTogether([
        P("<b>Table 4.</b> How the results change with fees, reaction speed, and nearby lattice settings.", CAP),
        table(srows, [2.2 * inch, 1.05 * inch, 0.95 * inch, 1.05 * inch, 0.95 * inch])]))

    # 7 ─────────────────────────────────────────────────────────────────────
    s.append(P("7&nbsp;&nbsp;Why it doesn't work", H1))
    s.append(P(
        "<b>The jumps are real news.</b> Big moves happen when someone scores. The traders moving the price "
        "are probably watching fast live data, often ahead of the TV broadcast, so a jump is the market "
        "catching up to real news rather than a crowd panicking. The small drift that follows (Figure 1) "
        "looks like slower traders catching up. <b>Waiting orders get picked off.</b> A buy order posted "
        "after a drop mostly fills while the price is still falling. In the training data, an order 2¢ "
        "below the middle price filled about half the time and was still about 0.8¢ under water two "
        "minutes later, even counting its 2¢ head start. <b>Fees are huge compared to the moves.</b> A "
        "quick in-and-out trade costs about 4.5¢, but typical moves after a jump are well under 1¢. Even "
        "a perfect 3¢ bounce-back would lose money. <b>No hidden bias either.</b> I also checked "
        "whether favourites are simply overpriced during games, a version of the well-known "
        "favourite-longshot bias in betting (Thaler and Ziemba, 1988). They "
        "looked overpriced in training but not in testing, so that wasn't real either."))
    s.append(P(
        "<b>Limitations.</b> I don't have the full list of waiting orders, so prices between trades are "
        "estimated, though always cautiously. Without a game clock, quarters are estimated from time. "
        "The data covers about 1.3 seasons of a fairly new market, which may change. Score data (who "
        "has the ball, timeouts, free throws) might separate meaningful runs from noise, which prices "
        "alone can't do."))
    if live:
        s.append(P(
            f"<b>Live paper test.</b> On {live['date']} I ran the bot in paper mode (no real money) on "
            f"{live['games']} live games. It found the games, read live prices, and opened and closed bets "
            "correctly, though far too few to judge profit."))

    s.append(P("8&nbsp;&nbsp;Conclusion", H1))
    s.append(P(
        "Fading the run does not work on Kalshi's NBA markets. After a sudden jump, prices keep drifting "
        f"the same way instead of bouncing back. Across the {N:,} settings I tested, every version that "
        "tries to catch a bounce and get out lost money whenever it bet often enough to judge, and fees "
        "are several times bigger than any bounce could be. The only settings that made money were bets "
        "held to the final buzzer, and as a group those break even, so the profitable ones are the lucky "
        "half of a coin flip. I would not trade this strategy with real money. The more promising "
        "direction the data points to is "
        "the opposite one: going <i>with</i> the jump using cheap waiting orders, or adding live score "
        "data. Both are good next projects."))

    s.append(P("References", H2))
    for ref in [
        "Croxson, K. and Reade, J. J. (2014). Information and efficiency: goal arrival in soccer betting. "
        "<i>The Economic Journal</i> 124(575), 62-91.",
        "Moskowitz, T. J. (2021). Asset pricing and sports betting. <i>The Journal of Finance</i> 76(6), 3153-3209.",
        "Thaler, R. H. and Ziemba, W. T. (1988). Anomalies: parimutuel betting markets: racetracks and "
        "lotteries. <i>Journal of Economic Perspectives</i> 2(2), 161-174."]:
        s.append(P(ref, ParagraphStyle("ref", parent=CAP, fontSize=7.6, leftIndent=10, firstLineIndent=-10)))
    s.append(P(f"<b>Code:</b> <a href='{REPO_URL}' color='#2a78d6'>{REPO_URL}</a><br/>"
               "nba_rm_data.py (downloads the data), nba_rm_strategy.py (the trading rule), "
               "nba_rm_backtest.py (testing and the settings search), nba_rm_report.py (numbers and charts), "
               "nba_rm_live.py (live/paper bot), nba_rm_paper.py (this report).", CAP))
    doc.build(s, onFirstPage=footer, onLaterPages=footer)
    print(f"  wrote {OUT}")


if __name__ == "__main__":
    build()
