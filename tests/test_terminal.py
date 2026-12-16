import io
import subprocess
import sys

import pytest

from physioload.terminal import print_table, run_streamed, tqdm


def test_plain_text_progress_has_counts_and_no_ansi():
    stream = io.StringIO()
    assert list(tqdm(range(3), file=stream, desc="test")) == [0, 1, 2]
    output = stream.getvalue()
    assert "100%" in output
    assert "3/3" in output
    assert "#" in output
    assert "\x1b" not in output


def test_streamed_child_output_and_failure(capsys):
    run_streamed([sys.executable, "-c", "import sys; sys.stdout.write('10%\\r100%\\n'); sys.stdout.flush()"])
    output = capsys.readouterr().out
    assert "10%" in output and "100%" in output
    with pytest.raises(subprocess.CalledProcessError) as error:
        run_streamed([sys.executable, "-c", "raise SystemExit(7)"])
    assert error.value.returncode == 7


def test_print_table_is_plain_text(capsys):
    import pandas as pd
    print_table(pd.DataFrame({"count": [3]}), pd.Series([4], name="result"))
    output = capsys.readouterr().out
    assert "count" in output and "result" in output
    assert "<table" not in output
