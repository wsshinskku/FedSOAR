import pytest

from fedsoar.cli import main


def test_cli_help(capsys) -> None:
    with pytest.raises(SystemExit) as result:
        main(["--help"])
    assert result.value.code == 0
    assert "usage: fedsoar " in capsys.readouterr().out
