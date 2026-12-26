"""Исполняется родителем через -I -S -B -c. До установки наблюдения нужен только sys."""

import sys

sequence = 0


def emit(kind, payload):
    global sequence
    sequence += 1
    print(ascii((sequence, kind, payload)), flush=True)


def audit(event, args):
    if event == "open":
        emit("open", args[0])
    elif event == "mmap.__new__":
        emit("mmap", args[:3])
    elif event in ("subprocess.Popen", "os.system", "os.chdir"):
        emit("forbidden", event)
        raise PermissionError(event)


def run():
    import atexit

    atexit.register(emit, "end", None)
    import hashlib
    import json
    from itertools import islice
    from pathlib import Path

    options = json.load(sys.stdin)
    root = Path.cwd()
    assert root == Path(options["cwd"])
    assert sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode
    assert not any(name.startswith("clip_lab") for name in sys.modules)
    assert sys.path and all(Path(p).is_relative_to(options["stdlib"]) for p in sys.path)
    sys.path[:] = [str(root), *sys.path, options["packages"]]
    paths = sys.path.copy()
    from clip_lab.datasets import DatasetError, ImageSample, iter_images, pilot_input
    from clip_lab.datasets.storage import verify_train

    if options["synthetic"]:
        # Те же размеры, что у модульной фикстуры. Все проверки включены.
        pilot_input._COUNT = 130
        pilot_input._SHAPE = (2, 3, 3)
    if options["probe"]:
        try:
            Path(options["probe"]).read_bytes()
        except FileNotFoundError:
            pass
        else:
            raise AssertionError("Ожидался отсутствующий файл")

    def encode_images(stream, ids):
        # Тестовый кодировщик возвращает ID и контрольную сумму байтов RGB.
        result = []
        for i, sample in enumerate(stream):
            assert type(sample) is ImageSample and sample.sample_id == ids[i]
            assert sample.image.mode == "r" and not sample.image.flags.writeable
            rgb = sample.image.tobytes()
            if options["synthetic"]:
                assert rgb == bytes((18 * i + j) % 256 for j in range(18))
                assert sample.sample_id == f"{i:064x}"
            result.append((sample.sample_id, hashlib.sha256(rgb).digest()))
        assert len(result) == len(ids)
        return result

    try:
        meta = pilot_input.verify_pilot_metadata(expected_profile_sha256=options["pin"])
        part = verify_train(meta)

        def images():
            return iter_images(meta.directory, "train", verified_part=part)

        full = encode_images(images(), part.ids)
        assert len(full) == 128 and part.tail_ids == part.ids[:127]
        if options["synthetic"]:
            tail = encode_images(islice(images(), 127), part.tail_ids)
            assert tail == full[:127]
        else:
            assert tuple(sid for sid, _ in full[:127]) == part.tail_ids
        result = dict(
            rows=meta.count,
            rgb=len(full),
            tail=len(part.tail_ids),
            shape=meta.shape,
            profile=meta.profile_sha256,
            extract=meta.extract_sha256,
            file=meta.extract_file_sha256,
            csv=meta.split_sha256,
            npy=meta.images_sha256,
            ids=meta.ids_sha256,
            tail_ids=meta.tail_ids_sha256,
        )
    except DatasetError as exc:
        result = {"refused": str(exc)}
    origins = {
        k: v.__file__
        for k, v in sys.modules.items()
        if k == "clip_lab" or k.startswith("clip_lab.")
    }
    assert sys.path == paths and Path.cwd() == root
    emit("origins", origins)
    emit("result", result)


if __name__ == "__main__":
    sys.addaudithook(audit)
    emit("start", None)
    run()
