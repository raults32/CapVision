"""Pruebas del generador de certificados HTTPS locales (Fase 9).

Se generan en una carpeta temporal: nunca tocan certs/ del proyecto ni el
almacén de certificados de Windows. No prueban la confianza en un iPhone real.
"""

import ipaddress

import pytest
from cryptography import x509
from cryptography.x509.oid import ExtendedKeyUsageOID

from backend.network import certificate_ips, is_private_ipv4
from scripts import generate_certs as gc


@pytest.fixture
def certs_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(gc, "CERTS", tmp_path)
    monkeypatch.setattr(gc, "CA_DIR", tmp_path / "ca")
    monkeypatch.setattr(gc, "CA_KEY", tmp_path / "ca" / "tapavision-ca.key")
    monkeypatch.setattr(gc, "CA_CERT", tmp_path / "ca" / "tapavision-ca.crt")
    monkeypatch.setattr(gc, "SERVER_KEY", tmp_path / "server.key")
    monkeypatch.setattr(gc, "SERVER_CERT", tmp_path / "server.crt")
    monkeypatch.setattr(gc, "lan_addresses", lambda: ["192.168.1.20"])
    return tmp_path


def load(path):
    return x509.load_pem_x509_certificate(path.read_bytes())


def test_genera_ca_y_certificado_de_servidor_validos_para_ios(certs_dir):
    info = gc.generate(["10.0.0.7"])
    assert info["created_ca"] is True
    ca, server = load(gc.CA_CERT), load(gc.SERVER_CERT)
    assert ca.extensions.get_extension_for_class(x509.BasicConstraints).value.ca is True
    assert server.extensions.get_extension_for_class(x509.BasicConstraints).value.ca is False
    assert server.issuer == ca.subject
    eku = server.extensions.get_extension_for_class(x509.ExtendedKeyUsage).value
    assert ExtendedKeyUsageOID.SERVER_AUTH in eku
    san = server.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    assert {"127.0.0.1", "192.168.1.20", "10.0.0.7"} <= {str(i) for i in san.get_values_for_type(x509.IPAddress)}
    assert "localhost" in san.get_values_for_type(x509.DNSName)
    days = (server.not_valid_after_utc - server.not_valid_before_utc).days
    assert days <= 398
    ca.public_key().verify(server.signature, server.tbs_certificate_bytes,
                           __import__("cryptography.hazmat.primitives.asymmetric.padding", fromlist=["x"]).PKCS1v15(),
                           server.signature_hash_algorithm)
    assert certificate_ips(gc.SERVER_CERT) >= {"192.168.1.20", "10.0.0.7"}


def test_reutiliza_la_ca_al_regenerar(certs_dir):
    gc.generate([])
    first = gc.fingerprint(load(gc.CA_CERT))
    info = gc.generate([])
    assert info["created_ca"] is False and gc.fingerprint(load(gc.CA_CERT)) == first
    assert gc.generate([], new_ca=True)["created_ca"] is True


def test_rechaza_ip_publica(certs_dir, capsys):
    assert gc.main(["--ip", "8.8.8.8"]) == 2
    assert not gc.SERVER_CERT.exists()


def test_no_imprime_claves_privadas(certs_dir, capsys):
    assert gc.main([]) == 0
    out = capsys.readouterr().out
    assert "PRIVATE KEY" not in out and "BEGIN" not in out


@pytest.mark.parametrize("ip,expected", [("192.168.0.4", True), ("10.1.2.3", True), ("172.20.0.1", True),
                                         ("8.8.8.8", False), ("127.0.0.1", False), ("abc", False)])
def test_ip_privada(ip, expected):
    assert is_private_ipv4(ip) is expected
    if expected:
        assert ipaddress.ip_address(ip).is_private
