import hashlib

from evaluation.check_model import file_problem


def test_file_problem_accepts_matching_files_and_flags_damage(tmp_path):
    path = tmp_path / "config.json"
    good = b'{"model_type": "qwen2_5_vl"}'
    size = len(good)
    sha256 = hashlib.sha256(good).hexdigest()
    blob_id = hashlib.sha1(f"blob {size}\0".encode() + good).hexdigest()

    assert file_problem(path, size, None, blob_id) == "missing"
    path.write_bytes(good)
    assert file_problem(path, size, sha256, blob_id) is None
    assert file_problem(path, size, None, blob_id) is None
    path.write_bytes(good[:10])
    assert "wrong size" in file_problem(path, size, None, blob_id)
    # A failed write can leave the right length filled with zeros.
    path.write_bytes(b"\0" * size)
    assert file_problem(path, size, None, blob_id) == "contents do not match"
    assert file_problem(path, size, sha256, blob_id) == "contents do not match"
