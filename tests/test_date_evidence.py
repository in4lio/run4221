import pytest

from run4221.researcher.date_evidence import supports_event_date


@pytest.mark.parametrize(
    ("value", "page", "quote", "expected"),
    [
        (
            "2027-11-15",
            "Die Verlosung läuft vom 1. Oktober bis zum 15. November 2027.",
            "15. November 2027",
            False,
        ),
        (
            "2027-11-15",
            "Die Verlosung endet lt. Veranstalter am 15. November 2027.",
            "15. November 2027",
            False,
        ),
        ("2027-11-12", "Deadline: 12 November 2027.", "12 November 2027", False),
        ("2027-11-12", "Sign-up closes on 12 November 2027.", "12 November 2027", False),
        (
            "2027-11-12",
            "Applications for the marathon close on 12 November 2027.",
            "12 November 2027",
            False,
        ),
        (
            "2027-09-19",
            "Registration for the Baden Marathon on 19 September 2027 is open.",
            "19 September 2027",
            True,
        ),
        (
            "2027-09-26",
            "The marathon is postponed to 26 September 2027 and all entries remain valid.",
            "26 September 2027",
            True,
        ),
        (
            "2027-09-26",
            "Registration closes for the Baden Marathon on 26 September 2027.",
            "26 September 2027",
            False,
        ),
        (
            "2027-11-15",
            "Registration opens on 1 October 2027 and closes on 15 November 2027.",
            "15 November 2027",
            False,
        ),
        (
            "2027-11-15",
            "Registration opens on 1 October 2027 "
            "and the marathon takes place on 15 November 2027.",
            "15 November 2027",
            True,
        ),
        (
            "2027-09-26",
            "26 September 2027 is the application deadline.",
            "26 September 2027",
            False,
        ),
        (
            "2027-09-26",
            "Entries are closed. The marathon is on 26 September 2027.",
            "26 September 2027",
            True,
        ),
        (
            "2027-09-26",
            "Race on 26 September 2027. Applications close next week.",
            "26 September 2027",
            True,
        ),
    ],
)
def test_date_role_uses_the_organizers_statement(value, page, quote, expected):
    assert supports_event_date(value, quote, page, "") is expected


@pytest.mark.parametrize(
    ("value", "page", "expected"),
    [
        ("2027-05-01", "Løbet afholdes den 1. maj 2027.", True),
        ("2027-03-07", "Løbet afholdes den 7. marts 2027.", True),
        ("2027-05-01", "La course a lieu le 1er mai 2027.", True),
        ("2027-03-07", "大会は2027年3月7日です。", True),
        ("2027-03-07", "受付は2027年3月7日までです。", False),
        ("2027-03-07", "大会は12027年3月7日です。", False),
        ("2027-05-12", "Race starts 2027-05-12T09:00:00+02:00.", True),
        ("2027-05-12", "Race starts 2027-05-12T25:00:00Z.", False),
        ("2027-05-12", "Race code 2027-05-12TBA.", False),
        ("2027-09-18", "Race weekend 18–19 September 2027.", False),
        ("2027-09-19", "Race weekend 18–19 September 2027.", False),
        ("2027-09-19", "Race weekend September 18 to September 19, 2027.", False),
        ("2027-09-18", "Race weekend 2027-09-18 to 2027-09-19.", False),
    ],
)
def test_printed_dates_and_ranges(value, page, expected):
    assert supports_event_date(value, page, page, "Marathon 2027") is expected


@pytest.mark.parametrize(
    ("value", "page", "expected"),
    [
        (
            "2027-09-26",
            "Registration is now open. The marathon takes place on 26 September 2027.",
            True,
        ),
        ("2027-09-26", "Registration opens in May. The race is on 26 September 2027.", True),
        ("2027-09-26", "Berlin Marathon 2027 – 26 September 2027", True),
        ("2027-09-26", "Sunday 26 September 2027 – 9:00 start", True),
        (
            "2027-09-26",
            "The marathon is on 26 September 2027 and 30,000 runners are expected.",
            True,
        ),
        ("2027-09-26", "Anmeldung für den Halbmarathon am 26. September 2027", True),
        ("2027-09-26", "Anmeldung für den Stadtlauf am 26. September 2027", True),
        ("2027-11-12", "The lottery for the marathon is on 12 November 2027.", False),
        ("2027-11-12", "Registration deadline\n12 November 2027", False),
        ("2027-09-26", "大会は2027年9月1日〜2027年9月26日です。", False),
        ("2027-09-26", "The races are on 25 and 26 September 2027.", False),
    ],
)
def test_review_date_context(value, page, expected):
    assert supports_event_date(value, page, page, "Marathon 2027") is expected
