import os

from medmonitor.pipelines.console import quiet_native_stderr


def test_quiet_native_stderr_hides_descriptor_output_and_restores_it(capfd):
    with quiet_native_stderr():
        os.write(2, b"log nativo\n")  # como o C++ do MediaPipe: direto no descritor 2
    os.write(2, b"depois\n")
    err = capfd.readouterr().err
    assert "log nativo" not in err
    assert "depois" in err
