"""Genera los certificados HTTPS locales de TapaVision AI (Fase 9).

Safari en iPhone solo permite la cámara en un contexto seguro (HTTPS). Este
script crea, SIN modificar el almacén de certificados de Windows:

* ``certs/ca/tapavision-ca.key``  clave privada de la autoridad local (NUNCA se comparte)
* ``certs/ca/tapavision-ca.crt``  certificado público de la autoridad (se instala en el iPhone)
* ``certs/server.key`` / ``certs/server.crt``  certificado del backend, firmado por esa autoridad,
  válido para ``localhost``, el nombre de la PC y sus IP privadas actuales.

La autoridad se reutiliza si ya existe: si cambia la IP de la PC basta con volver a
ejecutar el script; el iPhone sigue confiando sin reinstalar nada.

Uso::

    python -m scripts.generate_certs                 # crea/renueva el certificado del servidor
    python -m scripts.generate_certs --ip 192.168.1.50   # añade IP extra
    python -m scripts.generate_certs --new-ca        # nueva autoridad (hay que reinstalarla en el iPhone)
    python -m scripts.generate_certs --serve-ca      # sirve SOLO el certificado público de la CA para el iPhone

Ninguna clave privada se imprime en la terminal y certs/ está excluido de Git.
"""

from __future__ import annotations

import argparse
import datetime as dt
import ipaddress
import socket
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

from backend.network import is_private_ipv4, lan_addresses

ROOT = Path(__file__).resolve().parents[1]
CERTS = ROOT / "certs"
CA_DIR = CERTS / "ca"
CA_KEY = CA_DIR / "tapavision-ca.key"
CA_CERT = CA_DIR / "tapavision-ca.crt"
SERVER_KEY = CERTS / "server.key"
SERVER_CERT = CERTS / "server.crt"

CA_DAYS = 3650
SERVER_DAYS = 397        # iOS rechaza certificados de servidor con validez excesiva
CA_SERVE_PORT = 8001


def _now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def _new_key() -> rsa.RSAPrivateKey:
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


def _write_key(path: Path, key: rsa.RSAPrivateKey) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.TraditionalOpenSSL,
                                       serialization.NoEncryption()))


def _write_cert(path: Path, cert: x509.Certificate) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))


def fingerprint(cert: x509.Certificate) -> str:
    digest = cert.fingerprint(hashes.SHA256()).hex().upper()
    return ":".join(digest[i:i + 2] for i in range(0, len(digest), 2))


def create_ca() -> tuple[rsa.RSAPrivateKey, x509.Certificate]:
    key = _new_key()
    name = x509.Name([
        x509.NameAttribute(NameOID.COMMON_NAME, f"TapaVision AI Local CA ({socket.gethostname()})"),
        x509.NameAttribute(NameOID.ORGANIZATION_NAME, "TapaVision AI (desarrollo local)"),
    ])
    now = _now()
    cert = (
        x509.CertificateBuilder()
        .subject_name(name).issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - dt.timedelta(minutes=5))
        .not_valid_after(now + dt.timedelta(days=CA_DAYS))
        .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
        .add_extension(x509.KeyUsage(digital_signature=True, key_cert_sign=True, crl_sign=True,
                                     content_commitment=False, key_encipherment=False, data_encipherment=False,
                                     key_agreement=False, encipher_only=False, decipher_only=False), critical=True)
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), critical=False)
        .sign(key, hashes.SHA256())
    )
    return key, cert


def load_ca() -> tuple[rsa.RSAPrivateKey, x509.Certificate] | None:
    if not (CA_KEY.is_file() and CA_CERT.is_file()):
        return None
    key = serialization.load_pem_private_key(CA_KEY.read_bytes(), password=None)
    cert = x509.load_pem_x509_certificate(CA_CERT.read_bytes())
    if not isinstance(key, rsa.RSAPrivateKey) or cert.not_valid_after_utc <= _now() + dt.timedelta(days=30):
        return None
    return key, cert


def create_server_cert(ca_key: rsa.RSAPrivateKey, ca_cert: x509.Certificate, ips: list[str],
                       names: list[str]) -> tuple[rsa.RSAPrivateKey, x509.Certificate]:
    key = _new_key()
    alt: list[x509.GeneralName] = [x509.DNSName(n) for n in dict.fromkeys(names)]
    alt += [x509.IPAddress(ipaddress.ip_address(ip)) for ip in dict.fromkeys(ips)]
    now = _now()
    cert = (
        x509.CertificateBuilder()
        .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "TapaVision AI backend")]))
        .issuer_name(ca_cert.subject)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - dt.timedelta(minutes=5))
        .not_valid_after(now + dt.timedelta(days=SERVER_DAYS))
        .add_extension(x509.SubjectAlternativeName(alt), critical=False)
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(x509.KeyUsage(digital_signature=True, key_encipherment=True, content_commitment=False,
                                     data_encipherment=False, key_agreement=False, key_cert_sign=False,
                                     crl_sign=False, encipher_only=False, decipher_only=False), critical=True)
        .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), critical=False)
        .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()), critical=False)
        .sign(ca_key, hashes.SHA256())
    )
    return key, cert


def generate(extra_ips: list[str], new_ca: bool = False) -> dict:
    ca = None if new_ca else load_ca()
    created_ca = ca is None
    if ca is None:
        ca = create_ca()
        _write_key(CA_KEY, ca[0])
        _write_cert(CA_CERT, ca[1])
    host = socket.gethostname()
    ips = ["127.0.0.1", *lan_addresses(), *extra_ips]
    names = ["localhost", host, f"{host}.local"]
    key, cert = create_server_cert(ca[0], ca[1], ips, names)
    _write_key(SERVER_KEY, key)
    _write_cert(SERVER_CERT, cert)
    return {"created_ca": created_ca, "ca_cert": ca[1], "ips": list(dict.fromkeys(ips)), "names": names,
            "expires": cert.not_valid_after_utc}


def serve_ca(port: int) -> None:
    """Sirve por HTTP, una sola ruta, el certificado PÚBLICO de la CA (nunca claves)."""
    if not CA_CERT.is_file():
        print("No existe la autoridad local. Ejecute primero: python -m scripts.generate_certs")
        raise SystemExit(2)
    payload = CA_CERT.read_bytes()
    cert = x509.load_pem_x509_certificate(payload)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802 - API de http.server
            if self.path.split("?")[0] in ("/", "/tapavision-ca.crt"):
                self.send_response(200)
                self.send_header("Content-Type", "application/x-x509-ca-cert")
                self.send_header("Content-Disposition", 'attachment; filename="tapavision-ca.crt"')
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            else:
                self.send_error(404)

        def log_message(self, fmt, *args):
            print("  descarga solicitada desde", self.client_address[0])

    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    print("\nAbra en Safari del iPhone (misma red Wi-Fi) y acepte descargar el perfil:")
    for ip in lan_addresses() or ["<IP de la PC>"]:
        print(f"   http://{ip}:{port}/tapavision-ca.crt")
    print(f"\nHuella SHA-256 (compárela en Ajustes > General > VPN y gestión de dispositivos):\n   {fingerprint(cert)}")
    print("\nSolo se sirve el certificado PÚBLICO. Pulse Ctrl+C al terminar.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Certificados HTTPS locales de TapaVision AI.")
    parser.add_argument("--ip", action="append", default=[], help="IP privada adicional (repetible).")
    parser.add_argument("--new-ca", action="store_true", help="Crear una autoridad nueva (reinstalar en el iPhone).")
    parser.add_argument("--serve-ca", action="store_true", help="Servir el certificado público de la CA al iPhone.")
    parser.add_argument("--port", type=int, default=CA_SERVE_PORT, help="Puerto para --serve-ca.")
    args = parser.parse_args(argv)

    if args.serve_ca:
        serve_ca(args.port)
        return 0
    bad = [ip for ip in args.ip if not is_private_ipv4(ip)]
    if bad:
        print(f"Solo se admiten IP privadas de la red local: {', '.join(bad)}")
        return 2
    info = generate(args.ip, new_ca=args.new_ca)
    rel = lambda p: p.relative_to(ROOT).as_posix() if p.is_relative_to(ROOT) else p.name  # noqa: E731
    print("Certificados generados (no se suben a Git):")
    print(f"  servidor : {rel(SERVER_CERT)} (válido hasta {info['expires']:%Y-%m-%d})")
    print(f"  nombres  : {', '.join(info['names'])}")
    print(f"  IP       : {', '.join(info['ips'])}")
    print(f"  CA       : {rel(CA_CERT)} {'(NUEVA: instálela en el iPhone)' if info['created_ca'] else '(reutilizada)'}")
    print(f"  huella CA: {fingerprint(info['ca_cert'])}")
    print("\nLa clave privada de la CA queda en certs/ca/ y nunca debe compartirse.")
    if info["created_ca"]:
        print("Siguiente paso: python -m scripts.generate_certs --serve-ca  (ver docs/conexion_iphone.md)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
