from scanner.cli import _parse_csv


def test_parse_csv_splits_and_strips():
    assert _parse_csv(" saas, smallbusiness ,sysadmin") == ["saas", "smallbusiness", "sysadmin"]


def test_parse_csv_ignores_empty_segments():
    assert _parse_csv("saas,,smallbusiness") == ["saas", "smallbusiness"]
