"""Utilidades de red local sin dependencias pesadas (no importan TensorFlow).

Las usan el backend (para mostrar la URL del iPhone) y ``scripts.generate_certs``
(para incluir las IP de la PC en el certificado).
"""

from __future__ import annotations

import ipaddress
import socket
from pathlib import Path


def is_private_ipv4(ip: str) -> bool:
    try:
        addr = ipaddress.IPv4Address(ip)
    except ValueError:
        return False
    return addr.is_private and not addr.is_loopback and not addr.is_link_local


def lan_addresses() -> list[str]:
    """IPv4 privadas de esta PC (sin enviar tráfico a Internet)."""
    found: list[str] = []
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("10.255.255.255", 1))        # UDP: no envía paquetes, solo elige la interfaz
            found.append(sock.getsockname()[0])
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            found.append(str(info[4][0]))
    except OSError:
        pass
    return list(dict.fromkeys(ip for ip in found if is_private_ipv4(ip)))


def certificate_ips(cert_file: Path) -> set[str] | None:
    """IP incluidas en el certificado del servidor (None si no se puede leer)."""
    try:
        from cryptography import x509

        cert = x509.load_pem_x509_certificate(Path(cert_file).read_bytes())
        san = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
        return {str(ip) for ip in san.get_values_for_type(x509.IPAddress)}
    except Exception:                                   # noqa: BLE001 - solo es un aviso
        return None
