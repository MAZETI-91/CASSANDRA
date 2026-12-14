"""Windows DPAPI local encryption at rest for CASSANDRA sensitive memories (M5.2).

Uses Windows built-in ``crypt32.dll`` (``CryptProtectData`` / ``CryptUnprotectData``)
bound to the current Windows user account with ``CRYPTPROTECT_UI_FORBIDDEN`` so:
- Zero third-party crypto packages or plaintext key files are required.
- Encrypted sensitive records (e.g., an explicitly saved home address) can only
  be decrypted locally under the same Windows user account.
- Fails closed (raises ``SensitiveCryptoUnavailableError``) if OS DPAPI is
  unavailable — never silently falls back to storing sensitive values in plaintext.
"""

from __future__ import annotations

import base64
import ctypes
import os
from ctypes import wintypes
from typing import Optional

SCHEME_WINDOWS_DPAPI_V1 = "windows_dpapi_v1"
_CRYPTPROTECT_UI_FORBIDDEN = 0x01
_APP_ENTROPY_PREFIX = b"CASSANDRA-M5.2-LOCAL-SENSITIVE-VAULT::"


class SensitiveCryptoError(RuntimeError):
    """Base error raised when sensitive memory encryption/decryption fails."""


class SensitiveCryptoUnavailableError(SensitiveCryptoError):
    """Raised when secure local encryption at rest (Windows DPAPI) is unavailable."""


class _DATA_BLOB(ctypes.Structure):
    _fields_ = [
        ("cbData", wintypes.DWORD),
        ("pbData", ctypes.POINTER(ctypes.c_char)),
    ]


def _bytes_to_blob(data: bytes) -> tuple[_DATA_BLOB, ctypes.Array[ctypes.c_char]]:
    if not data:
        buf = ctypes.create_string_buffer(1)
        return _DATA_BLOB(0, buf), buf
    buf = ctypes.create_string_buffer(data, len(data))
    return _DATA_BLOB(len(data), buf), buf


def _blob_to_bytes_and_free(blob: _DATA_BLOB) -> bytes:
    try:
        if not blob.pbData or blob.cbData == 0:
            return b""
        return ctypes.string_at(blob.pbData, blob.cbData)
    finally:
        if blob.pbData:
            ctypes.windll.kernel32.LocalFree(blob.pbData)


def is_dpapi_available() -> bool:
    """Return True when Windows CryptProtectData/CryptUnprotectData are usable."""
    if os.name != "nt":
        return False
    try:
        crypt32 = ctypes.windll.crypt32
        kernel32 = ctypes.windll.kernel32
        return hasattr(crypt32, "CryptProtectData") and hasattr(
            crypt32, "CryptUnprotectData"
        ) and hasattr(kernel32, "LocalFree")
    except Exception:
        return False


class LocalSensitiveVault:
    """DPAPI-backed encryption wrapper for explicit user-approved sensitive records."""

    def __init__(self, *, force_unavailable: bool = False) -> None:
        self._force_unavailable = bool(force_unavailable)

    @property
    def is_available(self) -> bool:
        return (not self._force_unavailable) and is_dpapi_available()

    @property
    def scheme(self) -> str:
        return SCHEME_WINDOWS_DPAPI_V1

    def _build_entropy(self, associated_context: str = "") -> bytes:
        ctx = (associated_context or "").strip().encode("utf-8")
        return _APP_ENTROPY_PREFIX + ctx

    def encrypt_text(
        self,
        plaintext: str,
        *,
        associated_context: str = "",
    ) -> tuple[str, str]:
        """Encrypt UTF-8 plaintext using Windows DPAPI; returns ``(b64_cipher, scheme)``."""
        if not self.is_available:
            raise SensitiveCryptoUnavailableError(
                "Enkripsi lokal Windows DPAPI tidak tersedia; data sensitif tidak akan "
                "disimpan dalam bentuk teks biasa."
            )
        raw_bytes = (plaintext or "").encode("utf-8")
        if not raw_bytes:
            raise SensitiveCryptoError("Nilai sensitif tidak boleh kosong.")

        in_blob, _in_buf = _bytes_to_blob(raw_bytes)
        ent_blob, _ent_buf = _bytes_to_blob(self._build_entropy(associated_context))
        out_blob = _DATA_BLOB()

        crypt32 = ctypes.windll.crypt32
        ok = crypt32.CryptProtectData(
            ctypes.byref(in_blob),
            "CASSANDRA Sensitive Memory",
            ctypes.byref(ent_blob),
            None,
            None,
            _CRYPTPROTECT_UI_FORBIDDEN,
            ctypes.byref(out_blob),
        )
        if not ok:
            err_code = ctypes.GetLastError()
            raise SensitiveCryptoError(
                f"Windows DPAPI CryptProtectData gagal (error code {err_code})."
            )
        cipher_bytes = _blob_to_bytes_and_free(out_blob)
        return base64.b64encode(cipher_bytes).decode("ascii"), SCHEME_WINDOWS_DPAPI_V1

    def decrypt_text(
        self,
        ciphertext_b64: str,
        *,
        scheme: str = SCHEME_WINDOWS_DPAPI_V1,
        associated_context: str = "",
    ) -> str:
        """Decrypt a DPAPI base64 payload back into UTF-8 plaintext."""
        if scheme != SCHEME_WINDOWS_DPAPI_V1:
            raise SensitiveCryptoError(f"Skema enkripsi tidak dikenali: {scheme!r}")
        if not self.is_available:
            raise SensitiveCryptoUnavailableError(
                "Enkripsi lokal Windows DPAPI tidak tersedia untuk mendekripsi data sensitif."
            )
        try:
            cipher_bytes = base64.b64decode((ciphertext_b64 or "").encode("ascii"))
        except Exception as exc:
            raise SensitiveCryptoError("Ciphertext sensitif rusak/tidak valid.") from exc

        in_blob, _in_buf = _bytes_to_blob(cipher_bytes)
        ent_blob, _ent_buf = _bytes_to_blob(self._build_entropy(associated_context))
        out_blob = _DATA_BLOB()

        crypt32 = ctypes.windll.crypt32
        ok = crypt32.CryptUnprotectData(
            ctypes.byref(in_blob),
            None,
            ctypes.byref(ent_blob),
            None,
            None,
            _CRYPTPROTECT_UI_FORBIDDEN,
            ctypes.byref(out_blob),
        )
        if not ok:
            err_code = ctypes.GetLastError()
            raise SensitiveCryptoError(
                f"Windows DPAPI CryptUnprotectData gagal (error code {err_code})."
            )
        plain_bytes = _blob_to_bytes_and_free(out_blob)
        return plain_bytes.decode("utf-8")


def mask_sensitive_preview(record_type: str, label: str = "") -> str:
    """Return a safe non-revealing display mask for lists/logs."""
    clean_label = (label or record_type or "data sensitif").strip()
    return f"[Terenkripsi DPAPI · {clean_label}]"
