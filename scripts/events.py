"""Study events shared by the workflow scripts.

Each event is a UTC interval. Its *tag* names the output folders of the
correction step: ``FTA_<tag>_EPB`` and ``FTA_<tag>_OCB``. The tag is
``<start YYYYmmdd_HHMM>_<end HHMM>``, for example ``20120112_2030_0030``.

To analyse other intervals, either add rows here or use the ``--tag`` /
``--start --end`` / ``--events-file`` options of the individual scripts.
"""

from datetime import datetime

# number: (start UTC, end UTC)
EVENTS = {
    1: ("2011-11-07 03:30", "2011-11-07 07:30"),
    2: ("2011-12-07 17:30", "2011-12-07 21:30"),
    3: ("2011-12-08 15:30", "2011-12-08 19:30"),
    4: ("2012-01-12 15:30", "2012-01-12 19:30"),
    5: ("2012-01-12 20:30", "2012-01-13 00:30"),
    6: ("2012-01-20 15:30", "2012-01-20 19:30"),
    7: ("2012-01-21 22:00", "2012-01-22 01:30"),
}


def event_tag(start, end):
    """Folder tag for an interval given as datetimes."""
    return f"{start:%Y%m%d_%H%M}_{end:%H%M}"


def event_times(number):
    """(start, end) datetimes of a numbered study event."""
    start, end = EVENTS[number]
    return datetime.fromisoformat(start), datetime.fromisoformat(end)


EVENT_TAGS = {number: event_tag(*event_times(number)) for number in EVENTS}
