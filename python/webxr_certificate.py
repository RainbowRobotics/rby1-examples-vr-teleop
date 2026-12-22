"""HTTPS certificate and PIN of the WebXR page. Browsers offer WebXR to secure pages only."""
import datetime
import ipaddress
import os
import re
import secrets
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

DEFAULT_DIRECTORY = Path.home() / ".rby1_webxr"
VALID_DAYS = 3650


def ensure_certificate(addresses, directory=DEFAULT_DIRECTORY):
    """Creates the pair once and reuses it: a new certificate brings back the browser warning."""
    certificate_file, key_file = directory / "cert.pem", directory / "key.pem"
    if not (certificate_file.exists() and key_file.exists()):
        directory.mkdir(parents=True, exist_ok=True)
        key = ec.generate_private_key(ec.SECP256R1())
        _write_private(key_file, key.private_bytes(
            serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
        certificate_file.write_bytes(_self_signed(key, addresses).public_bytes(serialization.Encoding.PEM))
    return certificate_file, key_file


def new_pin():
    return f"{secrets.randbelow(10 ** 6):06d}"


def ensure_pin(directory=DEFAULT_DIRECTORY):
    """Creates the PIN once and reuses it, for a robot that starts the page at boot without a screen."""
    file = directory / "pin"
    if not file.exists():
        directory.mkdir(parents=True, exist_ok=True)
        _write_private(file, f"{new_pin()}\n".encode())
    pin = file.read_text().strip()
    if not re.fullmatch(r"[0-9]{6}", pin):
        raise SystemExit(f"{file} must hold 6 digits. Delete it to get a new PIN.")
    return pin


def _write_private(path, data):
    path.unlink(missing_ok=True)
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as file:
        file.write(data)


def _self_signed(key, addresses):
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "RB-Y1 WebXR teleoperation")])
    hosts = [x509.DNSName("localhost")]
    hosts += [x509.IPAddress(ipaddress.ip_address(a)) for a in dict.fromkeys(["127.0.0.1", *addresses])]
    now = datetime.datetime.now(datetime.timezone.utc)
    return (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - datetime.timedelta(days=1))
            .not_valid_after(now + datetime.timedelta(days=VALID_DAYS))
            .add_extension(x509.SubjectAlternativeName(hosts), critical=False)
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
            .sign(key, hashes.SHA256()))
