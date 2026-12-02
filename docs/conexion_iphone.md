# Conectar el iPhone a la computadora (Fase 9)

Safari en iOS **solo permite usar la cámara en una página HTTPS de confianza**. Por eso el backend usa un certificado firmado por una **autoridad certificadora (CA) local** que se crea en la PC y se instala, solo su parte pública, en el iPhone. No se modifica el almacén de certificados de Windows, no se desactiva ninguna validación y nada se publica en Internet.

> Estos pasos están documentados, pero **todavía no se han verificado en un iPhone real**. Anote en [pruebas_web.md](pruebas_web.md) lo que observe.

## Requisitos

- PC Windows y iPhone en la **misma red Wi-Fi** (no en una red de invitados con aislamiento de clientes).
- En Windows, esa red con perfil **Privado** (Configuración › Red e Internet › Wi-Fi › propiedades de la red).
- Proyecto instalado (`.venv` con `requirements.txt`) y frontend compilado:

```powershell
cd frontend
npm install
npm run build
cd ..
```

## 1. Generar los certificados (una vez; repetir si cambia la IP de la PC)

```powershell
.\.venv\Scripts\python.exe -m scripts.generate_certs
```

Crea `certs/ca/tapavision-ca.crt` (CA pública), `certs/ca/tapavision-ca.key` (clave privada de la CA, **nunca se comparte**) y `certs/server.crt` / `certs/server.key` para `localhost`, el nombre de la PC y sus IP privadas. La carpeta `certs/` está en `.gitignore`. Si la IP cambia, vuelva a ejecutar el comando: la CA se reutiliza y el iPhone no necesita reinstalar nada. Para una IP concreta: `--ip 192.168.1.50`.

## 2. Instalar la CA en el iPhone

1. En la PC:
   ```powershell
   .\.venv\Scripts\python.exe -m scripts.generate_certs --serve-ca
   ```
   Muestra una dirección `http://IP:8001/tapavision-ca.crt` y la **huella SHA-256** de la CA. Solo sirve el certificado público.
2. En el iPhone, abra esa dirección en **Safari** y acepte descargar el perfil.
3. **Ajustes › General › VPN y gestión de dispositivos** › *TapaVision AI Local CA* › **Instalar**. Compare la huella SHA-256 con la que muestra la PC.
4. **Ajustes › General › Información › Ajustes de confianza de certificados** › active **confianza total** para *TapaVision AI Local CA*.
5. En la PC pulse `Ctrl+C` para detener la descarga (el puerto 8001 ya no se necesita).

Para retirarla después: Ajustes › General › VPN y gestión de dispositivos › el perfil › Eliminar.

## 3. Permitir el puerto 8000 solo en la red privada

En **PowerShell como administrador** (una sola vez):

```powershell
New-NetFirewallRule -DisplayName "TapaVision AI" -Direction Inbound -Protocol TCP -LocalPort 8000 -Profile Private -Action Allow
```

No desactive el firewall ni abra puertos en el router. Para quitar la regla: `Remove-NetFirewallRule -DisplayName "TapaVision AI"`. Si usó `--serve-ca` y el iPhone no podía descargarlo, puede crear una regla temporal igual para el puerto 8001 y borrarla al terminar.

## 4. Iniciar y abrir

```powershell
.\iniciar_web.bat
```

La consola muestra el estado del modelo y la dirección, por ejemplo `https://192.168.1.50:8000`. Ábrala en Safari del iPhone, pulse **Iniciar cámara**, permita el acceso, deje el recuadro vacío y pulse **Calibrar fondo**. Luego coloque una taparrosca dentro del recuadro.

Opcional: en Safari, Compartir › **Añadir a pantalla de inicio** para abrirla como app.

## Solución de problemas

| Síntoma | Causa probable | Solución |
|---|---|---|
| "Esta conexión no es privada" | CA no instalada o sin confianza total | Repita el paso 2 (incluido el punto 4). |
| La página no carga | Firewall, otra red Wi-Fi o IP cambiada | Paso 3; verifique la IP con `ipconfig`; regenere los certificados. |
| "La cámara requiere HTTPS" | Se abrió con `http://` | Use `https://IP:8000`. |
| "Permiso de cámara denegado" | Permiso rechazado | Ajustes › Safari › Cámara › Permitir (o aA › Ajustes del sitio web) y recargue. |
| "Sin conexión con la PC" | Backend detenido o Wi-Fi caído | Revise la consola de la PC; la app reintenta sola. |
| "SIN MODELO ENTRENADO" | No hay modelo promovido en `models/` | Entrenar y promover el modelo (fase 6); la app no inventa resultados. |
| Aviso de IP no incluida al iniciar | La PC cambió de IP | `python -m scripts.generate_certs`. |
