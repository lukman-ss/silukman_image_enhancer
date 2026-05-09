"""Unit tests untuk BackendRegistry, BackendType, dan ModelCache."""

import pytest
from unittest.mock import MagicMock, patch, call

from inference.registry import (
    BackendRegistry,
    BackendType,
    ModelCache,
    get_backend_capabilities,
    validate_model_format,
    IncompatibleModelFormatError,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_mock_backend(available: bool = True) -> MagicMock:
    """Buat mock BackendInterface."""
    backend = MagicMock()
    backend.is_available.return_value = available
    return backend


def patch_backend_classes(available_map: dict[BackendType, bool]):
    """
    Context manager yang meng-patch _import_backend_class agar mengembalikan
    mock backend sesuai available_map.
    """
    instances: dict[BackendType, MagicMock] = {
        bt: make_mock_backend(avail) for bt, avail in available_map.items()
    }

    def fake_import(dotted_path: str):
        for bt, dotted in {
            BackendType.PYTORCH_CUDA: "inference.pytorch_cuda.PytorchCudaBackend",
            BackendType.ONNX_DIRECTML: "inference.onnx_directml.OnnxDirectMLBackend",
            BackendType.OPENCV_SR: "inference.opencv_sr.OpenCVSRBackend",
            BackendType.ONNX_CPU: "inference.onnx_cpu.OnnxCpuBackend",
        }.items():
            if dotted_path == dotted:
                # Kembalikan class-like callable yang menghasilkan instance mock
                return lambda bt=bt: instances[bt]
        raise ImportError(f"Unknown: {dotted_path}")

    return patch("inference.registry._import_backend_class", side_effect=fake_import), instances


# ---------------------------------------------------------------------------
# BackendType
# ---------------------------------------------------------------------------

class TestBackendType:
    def test_values(self):
        assert BackendType.ONNX_CPU.value == "onnx_cpu"
        assert BackendType.ONNX_DIRECTML.value == "onnx_directml"
        assert BackendType.PYTORCH_CUDA.value == "pytorch_cuda"

    def test_opencv_sr_value(self):
        assert BackendType.OPENCV_SR.value == "opencv_sr"

    def test_fallback_chain_order(self):
        chain = BackendRegistry.FALLBACK_CHAIN
        assert len(chain) == 4
        assert chain[0] == BackendType.PYTORCH_CUDA
        assert chain[1] == BackendType.ONNX_DIRECTML
        assert chain[2] == BackendType.OPENCV_SR
        assert chain[3] == BackendType.ONNX_CPU


# ---------------------------------------------------------------------------
# ModelCache
# ---------------------------------------------------------------------------

class TestModelCache:
    def test_get_returns_none_when_empty(self):
        cache = ModelCache()
        assert cache.get("model.onnx", BackendType.ONNX_CPU) is None

    def test_put_and_get(self):
        cache = ModelCache()
        backend = make_mock_backend()
        cache.put("model.onnx", BackendType.ONNX_CPU, backend)
        assert cache.get("model.onnx", BackendType.ONNX_CPU) is backend

    def test_different_keys_are_independent(self):
        cache = ModelCache()
        b1 = make_mock_backend()
        b2 = make_mock_backend()
        cache.put("model_a.onnx", BackendType.ONNX_CPU, b1)
        cache.put("model_b.onnx", BackendType.ONNX_CPU, b2)
        assert cache.get("model_a.onnx", BackendType.ONNX_CPU) is b1
        assert cache.get("model_b.onnx", BackendType.ONNX_CPU) is b2

    def test_same_model_different_backend_type(self):
        cache = ModelCache()
        b_cpu = make_mock_backend()
        b_dml = make_mock_backend()
        cache.put("model.onnx", BackendType.ONNX_CPU, b_cpu)
        cache.put("model.onnx", BackendType.ONNX_DIRECTML, b_dml)
        assert cache.get("model.onnx", BackendType.ONNX_CPU) is b_cpu
        assert cache.get("model.onnx", BackendType.ONNX_DIRECTML) is b_dml

    def test_invalidate_calls_unload_and_removes_entry(self):
        cache = ModelCache()
        backend = make_mock_backend()
        cache.put("model.onnx", BackendType.ONNX_CPU, backend)
        cache.invalidate("model.onnx", BackendType.ONNX_CPU)
        backend.unload.assert_called_once()
        assert cache.get("model.onnx", BackendType.ONNX_CPU) is None

    def test_invalidate_nonexistent_key_is_noop(self):
        cache = ModelCache()
        # Tidak boleh raise
        cache.invalidate("nonexistent.onnx", BackendType.ONNX_CPU)

    def test_clear_unloads_all_and_empties_cache(self):
        cache = ModelCache()
        b1 = make_mock_backend()
        b2 = make_mock_backend()
        cache.put("a.onnx", BackendType.ONNX_CPU, b1)
        cache.put("b.onnx", BackendType.ONNX_DIRECTML, b2)
        cache.clear()
        b1.unload.assert_called_once()
        b2.unload.assert_called_once()
        assert len(cache) == 0

    def test_len(self):
        cache = ModelCache()
        assert len(cache) == 0
        cache.put("a.onnx", BackendType.ONNX_CPU, make_mock_backend())
        assert len(cache) == 1
        cache.put("b.onnx", BackendType.ONNX_CPU, make_mock_backend())
        assert len(cache) == 2


# ---------------------------------------------------------------------------
# BackendRegistry — detect_available_backends
# ---------------------------------------------------------------------------

class TestDetectAvailableBackends:
    def test_all_available(self):
        available_map = {
            BackendType.PYTORCH_CUDA: True,
            BackendType.ONNX_DIRECTML: True,
            BackendType.OPENCV_SR: True,
            BackendType.ONNX_CPU: True,
        }
        patcher, _ = patch_backend_classes(available_map)
        with patcher:
            registry = BackendRegistry()
            result = registry.detect_available_backends()
        assert set(result) == {BackendType.PYTORCH_CUDA, BackendType.ONNX_DIRECTML, BackendType.OPENCV_SR, BackendType.ONNX_CPU}

    def test_only_cpu_available(self):
        available_map = {
            BackendType.PYTORCH_CUDA: False,
            BackendType.ONNX_DIRECTML: False,
            BackendType.OPENCV_SR: False,
            BackendType.ONNX_CPU: True,
        }
        patcher, _ = patch_backend_classes(available_map)
        with patcher:
            registry = BackendRegistry()
            result = registry.detect_available_backends()
        assert result == [BackendType.ONNX_CPU]

    def test_none_available(self):
        available_map = {
            BackendType.PYTORCH_CUDA: False,
            BackendType.ONNX_DIRECTML: False,
            BackendType.OPENCV_SR: False,
            BackendType.ONNX_CPU: False,
        }
        patcher, _ = patch_backend_classes(available_map)
        with patcher:
            registry = BackendRegistry()
            result = registry.detect_available_backends()
        assert result == []

    def test_does_not_call_initialize(self):
        """detect_available_backends() tidak boleh memanggil initialize()."""
        available_map = {
            BackendType.PYTORCH_CUDA: True,
            BackendType.ONNX_DIRECTML: True,
            BackendType.OPENCV_SR: True,
            BackendType.ONNX_CPU: True,
        }
        patcher, instances = patch_backend_classes(available_map)
        with patcher:
            registry = BackendRegistry()
            registry.detect_available_backends()
        for instance in instances.values():
            instance.initialize.assert_not_called()


# ---------------------------------------------------------------------------
# BackendRegistry — load_backend (lazy loading, task 2.5)
# ---------------------------------------------------------------------------

class TestLoadBackend:
    def test_returns_backend_instance(self):
        available_map = {
            BackendType.PYTORCH_CUDA: True,
            BackendType.ONNX_DIRECTML: True,
            BackendType.OPENCV_SR: True,
            BackendType.ONNX_CPU: True,
        }
        patcher, instances = patch_backend_classes(available_map)
        with patcher:
            registry = BackendRegistry()
            result = registry.load_backend(BackendType.ONNX_CPU)
        assert result is instances[BackendType.ONNX_CPU]

    def test_lazy_loading_second_call_returns_same_instance(self):
        """Panggilan kedua harus mengembalikan instance yang sama (tidak buat baru)."""
        available_map = {
            BackendType.PYTORCH_CUDA: True,
            BackendType.ONNX_DIRECTML: True,
            BackendType.OPENCV_SR: True,
            BackendType.ONNX_CPU: True,
        }
        patcher, instances = patch_backend_classes(available_map)
        with patcher:
            registry = BackendRegistry()
            first = registry.load_backend(BackendType.ONNX_CPU)
            second = registry.load_backend(BackendType.ONNX_CPU)
        assert first is second

    def test_does_not_call_initialize(self):
        """load_backend() tidak boleh memanggil initialize()."""
        available_map = {
            BackendType.PYTORCH_CUDA: True,
            BackendType.ONNX_DIRECTML: True,
            BackendType.OPENCV_SR: True,
            BackendType.ONNX_CPU: True,
        }
        patcher, instances = patch_backend_classes(available_map)
        with patcher:
            registry = BackendRegistry()
            registry.load_backend(BackendType.ONNX_CPU)
        instances[BackendType.ONNX_CPU].initialize.assert_not_called()

    def test_get_loaded_backend_returns_none_before_load(self):
        registry = BackendRegistry()
        assert registry.get_loaded_backend(BackendType.ONNX_CPU) is None

    def test_get_loaded_backend_returns_instance_after_load(self):
        available_map = {
            BackendType.PYTORCH_CUDA: True,
            BackendType.ONNX_DIRECTML: True,
            BackendType.OPENCV_SR: True,
            BackendType.ONNX_CPU: True,
        }
        patcher, instances = patch_backend_classes(available_map)
        with patcher:
            registry = BackendRegistry()
            registry.load_backend(BackendType.ONNX_CPU)
            result = registry.get_loaded_backend(BackendType.ONNX_CPU)
        assert result is instances[BackendType.ONNX_CPU]


# ---------------------------------------------------------------------------
# BackendRegistry — get_best_available (fallback chain, task 2.4)
# ---------------------------------------------------------------------------

class TestGetBestAvailable:
    def test_returns_cuda_when_available(self):
        available_map = {
            BackendType.PYTORCH_CUDA: True,
            BackendType.ONNX_DIRECTML: True,
            BackendType.OPENCV_SR: True,
            BackendType.ONNX_CPU: True,
        }
        patcher, instances = patch_backend_classes(available_map)
        with patcher:
            registry = BackendRegistry()
            result = registry.get_best_available()
        assert result is instances[BackendType.PYTORCH_CUDA]

    def test_falls_back_to_directml_when_cuda_unavailable(self):
        available_map = {
            BackendType.PYTORCH_CUDA: False,
            BackendType.ONNX_DIRECTML: True,
            BackendType.OPENCV_SR: True,
            BackendType.ONNX_CPU: True,
        }
        patcher, instances = patch_backend_classes(available_map)
        with patcher:
            registry = BackendRegistry()
            result = registry.get_best_available()
        assert result is instances[BackendType.ONNX_DIRECTML]

    def test_falls_back_to_opencv_sr_when_gpu_unavailable(self):
        available_map = {
            BackendType.PYTORCH_CUDA: False,
            BackendType.ONNX_DIRECTML: False,
            BackendType.OPENCV_SR: True,
            BackendType.ONNX_CPU: True,
        }
        patcher, instances = patch_backend_classes(available_map)
        with patcher:
            registry = BackendRegistry()
            result = registry.get_best_available()
        assert result is instances[BackendType.OPENCV_SR]

    def test_falls_back_to_cpu_when_gpu_unavailable(self):
        available_map = {
            BackendType.PYTORCH_CUDA: False,
            BackendType.ONNX_DIRECTML: False,
            BackendType.OPENCV_SR: False,
            BackendType.ONNX_CPU: True,
        }
        patcher, instances = patch_backend_classes(available_map)
        with patcher:
            registry = BackendRegistry()
            result = registry.get_best_available()
        assert result is instances[BackendType.ONNX_CPU]

    def test_raises_when_no_backend_available(self):
        available_map = {
            BackendType.PYTORCH_CUDA: False,
            BackendType.ONNX_DIRECTML: False,
            BackendType.OPENCV_SR: False,
            BackendType.ONNX_CPU: False,
        }
        patcher, _ = patch_backend_classes(available_map)
        with patcher:
            registry = BackendRegistry()
            with pytest.raises(RuntimeError, match="Tidak ada backend"):
                registry.get_best_available()


# ---------------------------------------------------------------------------
# BackendRegistry — model reuse (task 2.6)
# ---------------------------------------------------------------------------

class TestModelReuse:
    def test_get_or_initialize_calls_initialize_once(self):
        """initialize() hanya dipanggil sekali untuk model+backend yang sama."""
        available_map = {
            BackendType.PYTORCH_CUDA: True,
            BackendType.ONNX_DIRECTML: True,
            BackendType.OPENCV_SR: True,
            BackendType.ONNX_CPU: True,
        }
        patcher, instances = patch_backend_classes(available_map)
        with patcher:
            registry = BackendRegistry()
            b1 = registry.get_or_initialize(BackendType.ONNX_CPU, "model.onnx", {})
            b2 = registry.get_or_initialize(BackendType.ONNX_CPU, "model.onnx", {})

        assert b1 is b2
        instances[BackendType.ONNX_CPU].initialize.assert_called_once_with("model.onnx", {})

    def test_get_or_initialize_different_models_initialize_separately(self):
        """Model berbeda harus masing-masing di-initialize."""
        available_map = {
            BackendType.PYTORCH_CUDA: True,
            BackendType.ONNX_DIRECTML: True,
            BackendType.OPENCV_SR: True,
            BackendType.ONNX_CPU: True,
        }
        patcher, instances = patch_backend_classes(available_map)
        with patcher:
            registry = BackendRegistry()
            registry.get_or_initialize(BackendType.ONNX_CPU, "model_a.onnx", {})
            registry.get_or_initialize(BackendType.ONNX_CPU, "model_b.onnx", {})

        assert instances[BackendType.ONNX_CPU].initialize.call_count == 2

    def test_evict_model_calls_unload(self):
        available_map = {
            BackendType.PYTORCH_CUDA: True,
            BackendType.ONNX_DIRECTML: True,
            BackendType.OPENCV_SR: True,
            BackendType.ONNX_CPU: True,
        }
        patcher, instances = patch_backend_classes(available_map)
        with patcher:
            registry = BackendRegistry()
            registry.get_or_initialize(BackendType.ONNX_CPU, "model.onnx", {})
            registry.evict_model("model.onnx", BackendType.ONNX_CPU)

        instances[BackendType.ONNX_CPU].unload.assert_called_once()
        assert registry.model_cache.get("model.onnx", BackendType.ONNX_CPU) is None

    def test_clear_model_cache_unloads_all(self):
        available_map = {
            BackendType.PYTORCH_CUDA: True,
            BackendType.ONNX_DIRECTML: True,
            BackendType.OPENCV_SR: True,
            BackendType.ONNX_CPU: True,
        }
        patcher, instances = patch_backend_classes(available_map)
        with patcher:
            registry = BackendRegistry()
            registry.get_or_initialize(BackendType.ONNX_CPU, "model_a.onnx", {})
            registry.get_or_initialize(BackendType.ONNX_CPU, "model_b.onnx", {})
            registry.clear_model_cache()

        assert len(registry.model_cache) == 0

    def test_batch_n_jobs_same_preset_initialize_called_once(self):
        """
        Simulasi N batch jobs dengan preset yang sama:
        initialize() harus dipanggil tepat 1 kali (Req 13.1).
        """
        available_map = {
            BackendType.PYTORCH_CUDA: True,
            BackendType.ONNX_DIRECTML: True,
            BackendType.OPENCV_SR: True,
            BackendType.ONNX_CPU: True,
        }
        patcher, instances = patch_backend_classes(available_map)
        n_jobs = 10
        with patcher:
            registry = BackendRegistry()
            for _ in range(n_jobs):
                registry.get_or_initialize(BackendType.ONNX_CPU, "shared_model.onnx", {})

        instances[BackendType.ONNX_CPU].initialize.assert_called_once()


# ---------------------------------------------------------------------------
# BackendRegistry — exception handling during detection
# ---------------------------------------------------------------------------

class TestDetectAvailableBackendsExceptions:
    def test_import_error_during_detection_is_skipped(self):
        """
        Jika import backend class gagal (ImportError), backend tersebut
        dilewati dan tidak muncul di hasil — tidak raise exception.
        """
        def fake_import(dotted_path: str):
            if "pytorch_cuda" in dotted_path:
                raise ImportError("torch not installed")
            if "onnx_directml" in dotted_path:
                raise ImportError("onnxruntime-directml not installed")
            if "opencv_sr" in dotted_path:
                raise ImportError("opencv-contrib-python not installed")
            # CPU selalu berhasil
            mock_cls = MagicMock(return_value=make_mock_backend(available=True))
            return mock_cls

        with patch("inference.registry._import_backend_class", side_effect=fake_import):
            registry = BackendRegistry()
            result = registry.detect_available_backends()

        assert result == [BackendType.ONNX_CPU]

    def test_is_available_exception_is_skipped(self):
        """
        Jika is_available() raise exception, backend tersebut dilewati
        tanpa menghentikan deteksi backend lain.
        """
        def fake_import(dotted_path: str):
            if "pytorch_cuda" in dotted_path:
                bad_backend = MagicMock()
                bad_backend.is_available.side_effect = RuntimeError("CUDA init failed")
                return lambda: bad_backend
            if "onnx_directml" in dotted_path:
                bad_backend = MagicMock()
                bad_backend.is_available.side_effect = RuntimeError("DML init failed")
                return lambda: bad_backend
            if "opencv_sr" in dotted_path:
                bad_backend = MagicMock()
                bad_backend.is_available.side_effect = RuntimeError("OpenCV SR init failed")
                return lambda: bad_backend
            good_backend = make_mock_backend(available=True)
            return lambda: good_backend

        with patch("inference.registry._import_backend_class", side_effect=fake_import):
            registry = BackendRegistry()
            result = registry.detect_available_backends()

        assert result == [BackendType.ONNX_CPU]


# ---------------------------------------------------------------------------
# BackendRegistry — get_best_available exception path
# ---------------------------------------------------------------------------

class TestGetBestAvailableExceptions:
    def test_load_backend_exception_triggers_fallback(self):
        """
        Jika load_backend() raise exception untuk satu backend,
        get_best_available() harus mencoba backend berikutnya.
        """
        call_count = {"n": 0}

        def fake_import(dotted_path: str):
            call_count["n"] += 1
            if "pytorch_cuda" in dotted_path:
                raise RuntimeError("CUDA library missing")
            if "onnx_directml" in dotted_path:
                raise RuntimeError("DirectML not supported")
            # CPU berhasil
            return lambda: make_mock_backend(available=True)

        with patch("inference.registry._import_backend_class", side_effect=fake_import):
            registry = BackendRegistry()
            result = registry.get_best_available()

        assert result.is_available() is True


# ---------------------------------------------------------------------------
# BackendRegistry — get_or_initialize re-initialize after eviction
# ---------------------------------------------------------------------------

class TestGetOrInitializeAfterEviction:
    def test_reinitialize_after_evict(self):
        """
        Setelah evict_model(), get_or_initialize() harus memanggil
        initialize() lagi untuk model yang sama.
        """
        available_map = {
            BackendType.PYTORCH_CUDA: True,
            BackendType.ONNX_DIRECTML: True,
            BackendType.OPENCV_SR: True,
            BackendType.ONNX_CPU: True,
        }
        patcher, instances = patch_backend_classes(available_map)
        with patcher:
            registry = BackendRegistry()
            registry.get_or_initialize(BackendType.ONNX_CPU, "model.onnx", {})
            registry.evict_model("model.onnx", BackendType.ONNX_CPU)
            registry.get_or_initialize(BackendType.ONNX_CPU, "model.onnx", {})

        assert instances[BackendType.ONNX_CPU].initialize.call_count == 2

    def test_reinitialize_after_clear_cache(self):
        """
        Setelah clear_model_cache(), get_or_initialize() harus memanggil
        initialize() lagi untuk semua model.
        """
        available_map = {
            BackendType.PYTORCH_CUDA: True,
            BackendType.ONNX_DIRECTML: True,
            BackendType.OPENCV_SR: True,
            BackendType.ONNX_CPU: True,
        }
        patcher, instances = patch_backend_classes(available_map)
        with patcher:
            registry = BackendRegistry()
            registry.get_or_initialize(BackendType.ONNX_CPU, "model.onnx", {})
            registry.clear_model_cache()
            registry.get_or_initialize(BackendType.ONNX_CPU, "model.onnx", {})

        assert instances[BackendType.ONNX_CPU].initialize.call_count == 2


# ---------------------------------------------------------------------------
# BackendRegistry — unload on error during clear
# ---------------------------------------------------------------------------

class TestModelCacheUnloadError:
    def test_clear_continues_if_unload_raises(self):
        """
        Jika unload() raise exception, clear() harus tetap melanjutkan
        dan mengosongkan cache tanpa propagate exception.
        """
        cache = ModelCache()
        bad_backend = MagicMock()
        bad_backend.unload.side_effect = RuntimeError("unload failed")
        good_backend = make_mock_backend()

        cache.put("bad.onnx", BackendType.ONNX_CPU, bad_backend)
        cache.put("good.onnx", BackendType.ONNX_CPU, good_backend)

        # Tidak boleh raise
        cache.clear()

        assert len(cache) == 0
        good_backend.unload.assert_called_once()

    def test_invalidate_continues_if_unload_raises(self):
        """
        Jika unload() raise exception saat invalidate(), entry tetap
        dihapus dari cache dan tidak propagate exception.
        """
        cache = ModelCache()
        bad_backend = MagicMock()
        bad_backend.unload.side_effect = RuntimeError("unload failed")
        cache.put("bad.onnx", BackendType.ONNX_CPU, bad_backend)

        # Tidak boleh raise
        cache.invalidate("bad.onnx", BackendType.ONNX_CPU)

        assert cache.get("bad.onnx", BackendType.ONNX_CPU) is None


# ---------------------------------------------------------------------------
# get_backend_capabilities
# ---------------------------------------------------------------------------

class TestGetBackendCapabilities:
    def test_returns_dict_with_all_four_backends(self):
        caps = get_backend_capabilities()
        assert isinstance(caps, dict)
        assert "opencv_sr" in caps
        assert "onnx_cpu" in caps
        assert "onnx_directml" in caps
        assert "pytorch_cuda" in caps

    def test_each_backend_has_required_fields(self):
        caps = get_backend_capabilities()
        required_fields = {"supports_rgb", "supports_rgba", "supports_scale", "supports_gpu", "model_formats"}
        for backend_name, info in caps.items():
            assert required_fields == set(info.keys()), f"Backend '{backend_name}' missing fields"

    def test_opencv_sr_capabilities(self):
        caps = get_backend_capabilities()
        opencv = caps["opencv_sr"]
        assert opencv["supports_rgb"] is True
        assert opencv["supports_rgba"] is False
        assert opencv["supports_gpu"] is False
        assert ".pb" in opencv["model_formats"]

    def test_onnx_cpu_capabilities(self):
        caps = get_backend_capabilities()
        onnx_cpu = caps["onnx_cpu"]
        assert onnx_cpu["supports_gpu"] is False
        assert ".onnx" in onnx_cpu["model_formats"]

    def test_pytorch_cuda_capabilities(self):
        caps = get_backend_capabilities()
        cuda = caps["pytorch_cuda"]
        assert cuda["supports_gpu"] is True
        assert ".pt" in cuda["model_formats"]


# ---------------------------------------------------------------------------
# validate_model_format
# ---------------------------------------------------------------------------

class TestValidateModelFormat:
    def test_pb_with_opencv_sr_does_not_raise(self):
        """model.pb + OPENCV_SR → kompatibel, tidak raise."""
        validate_model_format("model.pb", BackendType.OPENCV_SR)

    def test_onnx_with_onnx_cpu_does_not_raise(self):
        """model.onnx + ONNX_CPU → kompatibel, tidak raise."""
        validate_model_format("model.onnx", BackendType.ONNX_CPU)

    def test_onnx_with_onnx_directml_does_not_raise(self):
        """model.onnx + ONNX_DIRECTML → kompatibel, tidak raise."""
        validate_model_format("model.onnx", BackendType.ONNX_DIRECTML)

    def test_pt_with_pytorch_cuda_does_not_raise(self):
        """model.pt + PYTORCH_CUDA → kompatibel, tidak raise."""
        validate_model_format("model.pt", BackendType.PYTORCH_CUDA)

    def test_pb_with_onnx_cpu_raises(self):
        """model.pb + ONNX_CPU → tidak kompatibel → IncompatibleModelFormatError."""
        with pytest.raises(IncompatibleModelFormatError):
            validate_model_format("model.pb", BackendType.ONNX_CPU)

    def test_onnx_with_opencv_sr_raises(self):
        """model.onnx + OPENCV_SR → tidak kompatibel → IncompatibleModelFormatError."""
        with pytest.raises(IncompatibleModelFormatError):
            validate_model_format("model.onnx", BackendType.OPENCV_SR)

    def test_error_message_mentions_format_backend_and_supported(self):
        """Error message harus menyebutkan format, backend, dan format yang didukung."""
        with pytest.raises(IncompatibleModelFormatError) as exc_info:
            validate_model_format("models/edsr_x4.pb", BackendType.ONNX_CPU)
        msg = str(exc_info.value)
        assert ".pb" in msg
        assert "onnx_cpu" in msg
        assert ".onnx" in msg

    def test_error_message_suggests_correct_backend(self):
        """Error message harus menyarankan backend yang tepat untuk format .pb."""
        with pytest.raises(IncompatibleModelFormatError) as exc_info:
            validate_model_format("model.pb", BackendType.ONNX_CPU)
        msg = str(exc_info.value)
        assert "opencv_sr" in msg

    def test_path_with_directory_uses_extension_correctly(self):
        """Path dengan direktori harus tetap menggunakan ekstensi yang benar."""
        validate_model_format("models/subdir/edsr_x2.pb", BackendType.OPENCV_SR)

    def test_uppercase_extension_is_handled(self):
        """Ekstensi huruf besar (.PB) harus diperlakukan sama dengan .pb."""
        validate_model_format("model.PB", BackendType.OPENCV_SR)
