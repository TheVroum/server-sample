import importlib
import traceback
try:
    # try a normal import and expose the module as _bladerf
    _bladerf = importlib.import_module("bladerf")
except Exception as e:
    _bladerf = None
    print("Failed to import 'bladerf' Python module:", e)
    traceback.print_exc()
# Lazy initialization of the device; keep variables defined
sdr = None
rx_ch = None

def init_sdr():
    global sdr, rx_ch
    if sdr is not None and rx_ch is not None:
        return  # Already initialized
    if _bladerf is None:
        print("bladerf module not available; SDR functions disabled.")
        return
    try:
        sdr = _bladerf.BladeRF()
        rx_ch = sdr.Channel(_bladerf.CHANNEL_RX(0))  # give it a 0 or 1
        print("Device info:", _bladerf.get_device_list()[0])
        print("libbladeRF version:", _bladerf.version())  # v2.5.0
        print("Firmware version:", sdr.get_fw_version())  # v2.4.0
        print("FPGA version:", sdr.get_fpga_version())    # v0.15.0
    except Exception as e:
        print(f"Failed to initialize bladeRF device: {e}")
        sdr = None
        rx_ch = None

import numpy as np
from typing import Optional, Any
import threading

# Note: Remplacez `_bladerf` par le nom correct de votre module bladeRF
# Je suppose que `sdr` et `rx_ch` sont passés ou disponibles dans le contexte
# Pour cet exemple, je les ajouterai comme paramètres optionnels avec un type générique `Any`

# Les types de la librairie bladeRF (ChannelLayout, Format) ne sont pas définis ici
# et seront donc représentés par 'Any' pour la clarté.
# Dans votre environnement, vous pourriez vouloir importer et utiliser les types réels.

def receive_samples_from_bladerf(
    sdr: Any,
    rx_ch: Any,
    num_samples: int,
    channel_layout: Any, # e.g., _bladerf.ChannelLayout.RX_X1
    sample_format: Any,  # e.g., _bladerf.Format.SC16_Q11
    buffer_size_samples: int = 8192,
    num_buffers: int = 16,
    num_transfers: int = 8,
    stream_timeout_ms: int = 3500
) -> np.ndarray:
    """
    Configure et exécute une réception synchrone (sync_rx) d'échantillons IQ
    depuis le périphérique bladeRF.

    Args:
        sdr: L'objet sdr (bladeRF) qui gère la communication.
        rx_ch: L'objet du canal de réception (e.g., sdr.channels[0]).
        num_samples: Le nombre total d'échantillons complexes à lire.
                     Si <= 0, la boucle sera infinie (jusqu'à interruption manuelle).
        channel_layout: La configuration des canaux (e.g., RX_X1).
        sample_format: Le format des échantillons (e.g., SC16_Q11).
        buffer_size_samples: Taille des buffers en nombre d'échantillons (par défaut: 8192).
        num_buffers: Nombre de buffers à allouer (par défaut: 16).
        num_transfers: Nombre de transferts (par défaut: 8).
        stream_timeout_ms: Timeout de la réception en millisecondes (par défaut: 3500).

    Returns:
        Un tableau numpy (np.complex64) contenant les échantillons IQ reçus.
    """
    # Constantes
    bytes_per_int16 = 2
    bytes_per_sample_iq = bytes_per_int16 * 2 # 2 int16 (I et Q) par échantillon complexe
    # Le facteur de mise à l'échelle (pour SC16_Q11)
    scale_factor = 2048.0 # 2^11 = 2048

    # 1. Configuration du flux synchrone
    print("Configuration du flux synchrone...")
    sdr.sync_config(
        layout=channel_layout,
        fmt=sample_format,
        num_buffers=num_buffers,
        buffer_size=buffer_size_samples, # en échantillons int16 (I et Q) *par canal*
        num_transfers=num_transfers,
        stream_timeout=stream_timeout_ms
    )

    # 2. Création du buffer de réception
    # buf contient des int16, donc sa taille est en octets: buffer_size_samples * bytes_per_int16 * nb_channels
    # Pour RX_X1, il y a deux int16 par échantillon complexe.
    buf_size_bytes = buffer_size_samples * bytes_per_sample_iq
    buf = bytearray(buf_size_bytes)
    
    # Stockage des échantillons IQ reçus
    if num_samples > 0:
        x = np.zeros(num_samples, dtype=np.complex64)
    else:
        # Initialisation pour une boucle infinie ou très longue
        # (peut nécessiter une gestion de la croissance du tableau)
        x = np.array([], dtype=np.complex64)

    # 3. Activation du module de réception
    print("Démarrage de la réception...")
    rx_ch.enable = True

    # 4. Boucle de réception
    num_samples_read = 0
    try:
        while num_samples <= 0 or num_samples_read < num_samples:
            
            # Calcul du nombre d'échantillons complexes à lire dans cette itération
            max_samples_in_buf = buffer_size_samples
            
            if num_samples > 0:
                # Si un nombre total est spécifié, lisons au maximum ce qui reste
                num_to_read = min(max_samples_in_buf, num_samples - num_samples_read)
            else:
                # Pour une lecture continue/infinie, lisons la taille maximale du buffer
                num_to_read = max_samples_in_buf

            if num_to_read == 0:
                break # Arrête si le compte est atteint
            
            # Lecture du flux dans le buffer (en nombre d'échantillons complexes)
            sdr.sync_rx(buf, num_to_read)
            
            # Conversion du bytearray en tableau numpy d'entiers
            samples_int16 = np.frombuffer(buf, dtype=np.int16, count=num_to_read * 2)

            # Conversion I/Q et mise à l'échelle
            # I: éléments pairs, Q: éléments impairs
            samples_iq = samples_int16[0::2] + 1j * samples_int16[1::2]
            samples_iq = samples_iq.astype(np.complex64) / scale_factor

            # Stockage des échantillons
            if num_samples > 0:
                # Mode lecture limitée: on place dans le tableau pré-alloué
                x[num_samples_read : num_samples_read + num_to_read] = samples_iq
            else:
                # Mode lecture infinie: on concatène (moins efficace, mais flexible)
                # *Note: Dans une application réelle, on utiliserait un autre mécanisme
                # pour la lecture continue, comme un callback ou une file d'attente.*
                x = np.concatenate((x, samples_iq))

            num_samples_read += num_to_read
            
            # Optionnel: Afficher la progression
            # if num_samples > 0 and num_samples_read % (num_samples // 10) == 0:
            #     print(f"Échantillons lus: {num_samples_read}/{num_samples}")

    except Exception as e:
        print(f"Erreur pendant la réception: {e}")
    finally:
        # 5. Désactivation du module et nettoyage
        print("Arrêt de la réception...")
        rx_ch.enable = False
    
    # 6. Affichage des diagnostics
    if num_samples_read > 0:
        print(f"Échantillons lus (total): {num_samples_read}")
        print(f"Premiers 10 échantillons IQ: {x[0:10]}")
        
        # Vérification de la surcharge (sur les échantillons réellement lus)
        max_amplitude = np.max(np.abs(x[0:num_samples_read]))
        print(f"Amplitude maximale absolue: {max_amplitude:.4f}")
        if max_amplitude > 0.95:
            print("AVERTISSEMENT: L'amplitude est proche de 1.0, le C.N.A pourrait être saturé (overloading). Réduisez le gain.")

    return x[0:num_samples_read] # Retourne uniquement les échantillons lus


import os
import datetime
from flask import Flask, send_from_directory, request, abort

# /home/jean/blade rf 1/1/server.py

app = Flask(__name__)
BASE_DIR = os.path.dirname(__file__)




@app.before_request
def ensure_sdr_initialized():
    # Called once when the first request is handled (works for 'flask run' too)
    init_sdr()


tented = 0
# add request teardown to call receive_samples_from_bladerf and append samples to yeses or noes lists
@app.teardown_request
def teardown_request(exception):
    # don't attempt sampling if not initialized or module missing
    global _bladerf, tented
    if not tented:
        _bladerf = _bladerf._bladerf
        tented = 1
    # resolve enums safely if present
    cl = getattr(_bladerf, "ChannelLayout", None)
    fmt = getattr(_bladerf, "Format", None)
    channel_layout = getattr(cl, "RX_X1", None) if cl is not None else None
    sample_format = getattr(fmt, "SC16_Q11", None) if fmt is not None else None

    path = request.path if request else None

    print((channel_layout, sample_format))

    try:
        samples = receive_samples_from_bladerf(
            sdr=sdr,
            rx_ch=rx_ch,
            num_samples=1000,
            channel_layout=channel_layout,
            sample_format=sample_format
        )
        if path == "/yes":
            yeses.append(samples)
        else:
            noes.append(samples)
        print(f"Background sampling done for {path}: {len(samples)}")
    except Exception as e:
        print(f"Error during teardown sample reception: {e}")


yeses = []
noes = []

# Safe import of bladerf (avoid NameError if module not installed)


# Store timestamps of incoming requests (ISO8601 UTC)
request_timestamps = []

@app.before_request
def record_timestamp():
    ts = datetime.datetime.utcnow().isoformat() + "Z"
    request_timestamps.append(ts)

# Removed teardown_request that created a NameError when _bladerf was missing.
# If you want to trigger receive_samples_from_bladerf on specific routes,
# call it explicitly inside those route handlers and ensure init_sdr() succeeded.

import random
@app.route("/", methods=["GET"])
def serve_index():
    """Randomly serve yes or no."""
    choice = random.choice(["yes", "no"])
    return send_from_directory(BASE_DIR, f"{choice}.html")

@app.route("/yes", methods=["GET"])
def serve_yes():
    """Serve a simple html page with a centered "yes" text."""
    return send_from_directory(BASE_DIR, "yes.html")

@app.route("/no", methods=["GET"])
def serve_no():
    """Serve a simple html page with a centered "no" text."""
    return send_from_directory(BASE_DIR, "no.html")

# Optional endpoint to show stored timestamps (for debugging)
@app.route("/_timestamps", methods=["GET"])
def get_timestamps():
    return {"count": len(request_timestamps), "timestamps": request_timestamps}



import pickle

# add flush endpoint to clear yeses and noes lists to pickle files
@app.route("/flush", methods=["GET"])
def flush_samples():
    yes_file = os.path.join(BASE_DIR, "yes_samples.pkl")
    no_file = os.path.join(BASE_DIR, "no_samples.pkl")
    try:
        with open(yes_file, "wb") as yf:
            pickle.dump(yeses, yf)
        with open(no_file, "wb") as nf:
            pickle.dump(noes, nf)
        # Clear the lists after flushing
        yeses.clear()
        noes.clear()
        return {"status": "success", "message": "Samples flushed to files."}
    except Exception as e:
        return {"status": "error", "message": str(e)}, 500
















if __name__ == "__main__":
    # Initialize bladeRF device if available (optional)
    init_sdr()
    # Listen on all interfaces for convenience; change as needed.
    app.run(host="0.0.0.0", port=5000)