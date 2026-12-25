"""TLS/HTTPS certificate helpers for Hibana servers and CLI clients. Standard library only (no torch)."""

from __future__ import annotations

import ipaddress
import os
import secrets
import socket
import ssl
import subprocess
from pathlib import Path


def default_cert_paths(results: Path) -> tuple[Path, Path]:
    """Location of Hibana's auto-generated self-signed TLS certificate and private key."""
    tls_dir = results / "tls"
    return tls_dir / "server.crt", tls_dir / "server.key"


def _local_ips() -> list[str]:
    """All local global/site IP addresses on this host so `--https --host 0.0.0.0` validates against every reachable IP."""
    ips: list[str] = []
    try:
        out = subprocess.run(["ip", "-o", "addr", "show", "scope", "global"], capture_output=True, text=True, timeout=5).stdout
        for line in out.splitlines():
            parts = line.split()
            for kind in ("inet", "inet6"):
                if kind in parts:
                    raw = parts[parts.index(kind) + 1].split("/")[0]
                    try:
                        ip = ipaddress.ip_address(raw)
                        if not ip.is_link_local:
                            ips.append(str(ip))
                    except ValueError:
                        pass
    except (OSError, subprocess.TimeoutExpired):
        pass
    return ips


def _host_san_entry(host: str) -> str | None:
    raw = host.strip().strip("[]")
    if not raw or raw in ("0.0.0.0", "::", "localhost", "127.0.0.1", "::1"):
        return None
    try:
        return f"IP:{ipaddress.ip_address(raw)}"
    except ValueError:
        return f"DNS:{raw}"


def _san_entries(host: str) -> str:
    entries = ["DNS:localhost", "IP:127.0.0.1", "IP:::1"]
    hostname = socket.gethostname()
    if hostname and hostname != "localhost":
        entries.append(f"DNS:{hostname}")
    for ip in _local_ips():
        entries.append(f"IP:{ip}")
    extra = _host_san_entry(host)
    if extra is not None:
        entries.append(extra)
    return ",".join(dict.fromkeys(entries))


def _cert_usable(cert: Path, key: Path, host: str) -> bool:
    if not (cert.is_file() and key.is_file()):
        return False
    try:
        res = subprocess.run(
            ["openssl", "x509", "-in", str(cert), "-noout", "-checkend", "86400", "-text"],
            capture_output=True, text=True, timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return True
    if res.returncode != 0:
        return False
    extra = _host_san_entry(host)
    if extra is not None:
        needle = f"IP Address:{extra[3:]}" if extra.startswith("IP:") else extra
        if needle not in res.stdout:
            return False
    return True


def ensure_self_signed(cert: Path, key: Path, host: str = "127.0.0.1", days: int = 365) -> tuple[Path, Path]:
    """Generate a local self-signed RSA-2048 TLS certificate and key with SANs if missing or expired."""
    if _cert_usable(cert, key, host):
        return cert, key
    for parent in (cert.parent, key.parent):
        parent.mkdir(parents=True, exist_ok=True)
        os.chmod(parent, 0o700)
    nonce = f"{os.getpid()}.{secrets.token_hex(6)}"
    tmp_cert = cert.with_name(f".{cert.name}.{nonce}.tmp")
    tmp_key = key.with_name(f".{key.name}.{nonce}.tmp")
    # Create the private key file at 0o600 before openssl writes to it so it is never world-readable.
    fd = os.open(tmp_key, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.close(fd)
    san = _san_entries(host)
    cmd = [
        "openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-sha256",
        "-days", str(days),
        "-subj", "/CN=localhost",
        "-addext", f"subjectAltName={san}",
        "-addext", "keyUsage=digitalSignature,keyEncipherment",
        "-addext", "extendedKeyUsage=serverAuth",
        "-keyout", str(tmp_key),
        "-out", str(tmp_cert),
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    except FileNotFoundError as exc:
        for p in (tmp_cert, tmp_key):
            p.unlink(missing_ok=True)
        raise RuntimeError("openssl is required to generate self-signed TLS certificates (install openssl or pass --ssl-certfile/--ssl-keyfile)") from exc
    except subprocess.TimeoutExpired as exc:
        for p in (tmp_cert, tmp_key):
            p.unlink(missing_ok=True)
        raise RuntimeError("openssl timed out while generating self-signed TLS certificate") from exc
    if res.returncode != 0:
        for p in (tmp_cert, tmp_key):
            p.unlink(missing_ok=True)
        raise RuntimeError(f"failed to generate self-signed TLS certificate via openssl: {res.stderr.strip()}")
    os.chmod(tmp_key, 0o600)
    os.chmod(tmp_cert, 0o644)
    tmp_key.replace(key)
    tmp_cert.replace(cert)
    return cert, key


def combined_ca_bundle(extra_ca: Path, out: Path) -> Path:
    """Write a CA bundle combining the system trust store with `extra_ca` so child processes keep outbound HTTPS working."""
    parts: list[str] = []
    sys_ca = ssl.get_default_verify_paths().cafile
    if sys_ca and Path(sys_ca).is_file():
        parts.append(Path(sys_ca).read_text())
    else:
        try:
            import certifi
            parts.append(Path(certifi.where()).read_text())
        except Exception:  # noqa: BLE001
            pass
    parts.append(extra_ca.read_text())
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.{os.getpid()}.{secrets.token_hex(6)}.tmp")
    tmp.write_text("\n".join(p.rstrip() for p in parts if p.strip()) + "\n")
    os.chmod(tmp, 0o644)
    tmp.replace(out)
    return out


def prepare_server_tls(
    *,
    https: bool,
    ssl_certfile: str | Path | None,
    ssl_keyfile: str | Path | None,
    ssl_ca_certs: str | Path | None = None,
    results: Path | None = None,
    host: str = "127.0.0.1",
) -> tuple[str | None, str | None, str | None]:
    """Validate explicit TLS paths or materialize a self-signed cert when `https=True`.

    Returns `(certfile, keyfile, ca_certs)` as strings (or `(None, None, None)` for plain HTTP).
    """
    cert = Path(ssl_certfile).expanduser() if ssl_certfile else None
    key = Path(ssl_keyfile).expanduser() if ssl_keyfile else None
    ca = Path(ssl_ca_certs).expanduser() if ssl_ca_certs else None
    if bool(cert) != bool(key):
        raise ValueError("HIBANA_SSL_CERTFILE and HIBANA_SSL_KEYFILE must both be set")
    if cert is not None and key is not None:
        if not cert.is_file():
            raise FileNotFoundError(f"TLS certificate not found: {cert}")
        if not key.is_file():
            raise FileNotFoundError(f"TLS private key not found: {key}")
    elif https:
        if results is None:
            results = Path.home() / ".local" / "share" / "hibana"
        cert, key = default_cert_paths(results)
        ensure_self_signed(cert, key, host=host)
    else:
        return None, None, None
    if ca is not None and not ca.is_file():
        raise FileNotFoundError(f"TLS CA bundle not found: {ca}")
    return str(cert), str(key), str(ca) if ca is not None else None


def client_ssl_context(
    ca_certs: str | Path | None = None,
    *,
    insecure: bool = False,
) -> ssl.SSLContext:
    """SSL context for Hibana CLI clients talking to an HTTPS server (augments the system CA store)."""
    if insecure:
        return ssl._create_unverified_context()
    ctx = ssl.create_default_context()
    if ca_certs and Path(ca_certs).is_file():
        ctx.load_verify_locations(cafile=str(ca_certs))
    return ctx
