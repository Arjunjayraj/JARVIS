"""Private-VPN bind guard and self-signed TLS certificate management for Android bridge."""

from __future__ import annotations

import ipaddress
import os
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

from security.audit import audit_event

_CGNAT_VPN_NETWORK = ipaddress.ip_network("100.64.0.0/10")


def validate_private_bind_host(host: str) -> str:
    """Allow binding only to loopback, RFC1918/ULA private, or 100.64.0.0/10 VPN IPs."""
    raw = host.strip()
    if raw.lower() == "localhost":
        return "127.0.0.1"
    try:
        ip = ipaddress.ip_address(raw)
    except ValueError as exc:
        raise ValueError(
            f"Android bridge bind host must be a private/loopback IP address, got {host!r}."
        ) from exc

    if ip.is_unspecified:
        raise ValueError(
            f"Refusing wildcard bind address {host!r}. Bind to 127.0.0.1 or a private VPN IP instead."
        )
    if ip.is_loopback or ip.is_private:
        return str(ip)
    if isinstance(ip, ipaddress.IPv4Address) and ip in _CGNAT_VPN_NETWORK:
        return str(ip)

    raise ValueError(
        f"Refusing non-private bind address {host!r}. "
        "Use loopback (127.0.0.1), LAN private IP, or private VPN IP (e.g. Tailscale/WireGuard 100.64.0.0/10)."
    )


@dataclass(frozen=True)
class TlsCertInfo:
    """Paths and SHA-256 fingerprint for the bridge TLS certificate."""

    cert_path: Path
    key_path: Path
    fingerprint_sha256: str
    created: bool


def cert_fingerprint_sha256(cert_path: Path) -> str:
    """Return formatted SHA-256 fingerprint of a PEM X.509 certificate."""
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes

    cert_bytes = cert_path.read_bytes()
    cert = x509.load_pem_x509_certificate(cert_bytes)
    digest = cert.fingerprint(hashes.SHA256())
    return "sha256:" + ":".join(f"{b:02X}" for b in digest)


def ensure_tls_certificate(
    cert_path: Path,
    key_path: Path,
    *,
    bind_host: str = "127.0.0.1",
    validity_days: int = 365,
) -> TlsCertInfo:
    """Ensure a 0600 self-signed RSA-2048 TLS certificate/key pair exists."""
    cert_file = Path(cert_path).expanduser()
    key_file = Path(key_path).expanduser()
    cert_file.parent.mkdir(parents=True, exist_ok=True)
    key_file.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(cert_file.parent, 0o700)
    os.chmod(key_file.parent, 0o700)

    if cert_file.is_file() and key_file.is_file():
        os.chmod(cert_file, 0o600)
        os.chmod(key_file, 0o600)
        return TlsCertInfo(
            cert_path=cert_file,
            key_path=key_file,
            fingerprint_sha256=cert_fingerprint_sha256(cert_file),
            created=False,
        )

    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID

    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    now = datetime.now(timezone.utc)
    subject = issuer = x509.Name(
        [
            x509.NameAttribute(NameOID.COMMON_NAME, "jarvis.local"),
            x509.NameAttribute(NameOID.ORGANIZATION_NAME, "JARVIS Local Assistant"),
        ]
    )

    san_entries: list[x509.GeneralName] = [
        x509.DNSName("localhost"),
        x509.DNSName("jarvis.local"),
        x509.IPAddress(ipaddress.ip_address("127.0.0.1")),
    ]
    try:
        ip = ipaddress.ip_address(validate_private_bind_host(bind_host))
        ip_entry = x509.IPAddress(ip)
        if ip_entry not in san_entries:
            san_entries.append(ip_entry)
    except ValueError:
        pass

    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(private_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=5))
        .not_valid_after(now + timedelta(days=max(1, int(validity_days))))
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(x509.SubjectAlternativeName(san_entries), critical=False)
        .sign(private_key, hashes.SHA256())
    )

    key_pem = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    cert_pem = cert.public_bytes(serialization.Encoding.PEM)

    key_fd = os.open(key_file, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
    with os.fdopen(key_fd, "wb") as kf:
        kf.write(key_pem)
    os.chmod(key_file, 0o600)

    cert_fd = os.open(cert_file, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
    with os.fdopen(cert_fd, "wb") as cf:
        cf.write(cert_pem)
    os.chmod(cert_file, 0o600)

    fingerprint = cert_fingerprint_sha256(cert_file)
    audit_event(
        action="tls_cert_generated",
        actor="android",
        status="ok",
        details={"fingerprint": fingerprint},
    )
    return TlsCertInfo(
        cert_path=cert_file,
        key_path=key_file,
        fingerprint_sha256=fingerprint,
        created=True,
    )
