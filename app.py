import os
import io
from flask import Flask, request, jsonify, send_from_directory
# from flask_cors import CORS  # removed, using manual CORS headers
import numpy as np
from PIL import Image

# TensorFlow/Keras
try:
    import tensorflow as tf
except Exception as e:
    tf = None

# --- Compatibility shim for legacy Keras models (.h5) that include 'batch_shape' in InputLayer config ---
# Keras 3 no longer accepts 'batch_shape' in InputLayer kwargs. Provide a drop-in replacement that
# converts batch_shape -> input_shape so old models can be deserialized.
if tf is not None:
    class CompatInputLayer(tf.keras.layers.InputLayer):
        def __init__(self, *args, **kwargs):
            batch_shape = kwargs.pop('batch_shape', None)
            if batch_shape is not None and 'input_shape' not in kwargs:
                try:
                    # Expect format: [None, H, W, C] or (None, ...)
                    if isinstance(batch_shape, (list, tuple)) and len(batch_shape) >= 2:
                        kwargs['input_shape'] = tuple(batch_shape[1:])
                except Exception:
                    pass
            super().__init__(*args, **kwargs)
else:
    CompatInputLayer = None

# --- Shim untuk DTypePolicy pada model lama ---
# Beberapa model .h5 menyimpan konfigurasi dtype sebagai objek 'DTypePolicy'. Di Keras 3,
# hal ini kadang gagal saat deserialisasi. Berikut kompatibilitas agar tetap terbaca.
if tf is not None:
    try:
        DTypePolicyClass = tf.keras.DTypePolicy
    except Exception:
        DTypePolicyClass = None
    # Pastikan default policy float32 agar aman untuk inferensi
    try:
        tf.keras.mixed_precision.set_global_policy('float32')
    except Exception:
        pass
else:
    DTypePolicyClass = None
app = Flask(__name__)
# Fallback untuk DTypePolicy dari paket keras (kompatibilitas Keras 3)
try:
    from keras.mixed_precision import DTypePolicy as KerasDTypePolicy  # type: ignore
except Exception:
    try:
        import keras  # type: ignore
        KerasDTypePolicy = getattr(keras, 'DTypePolicy', None)
    except Exception:
        KerasDTypePolicy = None

# Sinkronisasi: jika tf.keras tidak punya DTypePolicy, gunakan dari keras bila ada
try:
    DTypePolicyClass
except NameError:
    DTypePolicyClass = None
if DTypePolicyClass is None and KerasDTypePolicy is not None:
    DTypePolicyClass = KerasDTypePolicy

# Kelas kompatibilitas untuk deserialisasi objek 'DTypePolicy' pada model .h5 lama
class DummyDTypePolicy:
    @staticmethod
    def from_config(config):
        name = (config or {}).get('name', 'float32')
        try:
            import tensorflow as tf  # late import untuk safety
            return tf.keras.mixed_precision.Policy(name)
        except Exception:
            return None

# Paths for models and dataset classes
MODEL_PATHS = {
    'kelapa': os.path.join('model', 'model_kelapa_terbaik.h5'),
    'jagung': os.path.join('model', 'model_jagung_terbaik.h5'),
    'pisang': os.path.join('model', 'model_pisang_terbaik.h5'),
}

DATASET_DIR_MAP = {
    'kelapa': os.path.join('tumbuhan_monokotil', 'KELAPA'),
    'jagung': os.path.join('tumbuhan_monokotil', 'JAGUNG'),
    'pisang': os.path.join('tumbuhan_monokotil', 'PISANG'),
}

# Cache for models and class names
MODELS = {}
CLASS_NAMES = {}


def _ensure_tensorflow():
    if tf is None:
        raise RuntimeError("TensorFlow tidak terpasang. Silakan pasang 'tensorflow' atau 'tensorflow-macos' terlebih dahulu.")


def get_class_names(species: str):
    """Load class names from dataset folder, sorted alphabetically."""
    if species in CLASS_NAMES:
        return CLASS_NAMES[species]
    base_dir = DATASET_DIR_MAP.get(species)
    if not base_dir or not os.path.isdir(base_dir):
        raise FileNotFoundError(f"Folder dataset untuk '{species}' tidak ditemukan: {base_dir}")
    names = sorted([
        d for d in os.listdir(base_dir)
        if os.path.isdir(os.path.join(base_dir, d))
    ])
    if not names:
        raise ValueError(f"Tidak menemukan kelas di folder dataset: {base_dir}")
    CLASS_NAMES[species] = names
    return names


def load_model(species: str):
    """Memuat model dari file .h5 jika belum ada di memori."""
    global MODELS, CLASS_NAMES
    if species not in MODELS:
        _ensure_tensorflow()
        model_path = MODEL_PATHS.get(species)
        if not model_path or not os.path.exists(model_path):
            raise ValueError(f"Model untuk '{species}' tidak ditemukan di '{model_path}'.")
        
        # Custom objects untuk kompatibilitas deserialisasi
        custom_objects = {}
        if CompatInputLayer is not None:
            custom_objects['InputLayer'] = CompatInputLayer
        # Pastikan DTypePolicy selalu tersedia untuk model lama
        custom_objects['DTypePolicy'] = DummyDTypePolicy
        custom_objects['Policy'] = DummyDTypePolicy
        if DTypePolicyClass is not None:
            # Jika ada kelas asli, tambahkan juga sebagai alias
            custom_objects['TFDTypePolicy'] = DTypePolicyClass
        if not custom_objects:
            custom_objects = None
        
        # Coba muat model tanpa kompilasi untuk mengatasi error versi TF/Keras
        try:
            MODELS[species] = tf.keras.models.load_model(model_path, compile=False, custom_objects=custom_objects)
        except Exception as e:
            # Fallback jika gagal, coba muat seperti biasa
            print(f"Gagal memuat model dengan compile=False, mencoba lagi: {e}")
            MODELS[species] = tf.keras.models.load_model(model_path, custom_objects=custom_objects)

        CLASS_NAMES[species] = get_class_names(species)

    return MODELS[species]


def preprocess_image(img: Image.Image, model):
    """Resize and normalize image based on model input shape."""
    input_shape = getattr(model, 'input_shape', None)
    # Handle possible list of input shapes (e.g., multiple inputs)
    if isinstance(input_shape, list):
        input_shape = input_shape[0]
    # Default fallback
    height, width, channels = 224, 224, 3
    if isinstance(input_shape, tuple) and len(input_shape) >= 4:
        # expect (None, H, W, C)
        if input_shape[1] is not None:
            height = int(input_shape[1])
        if input_shape[2] is not None:
            width = int(input_shape[2])
        if input_shape[3] is not None:
            channels = int(input_shape[3])
    # Convert and resize
    img = img.convert('RGB')
    img = img.resize((width, height))
    arr = np.array(img).astype(np.float32) / 255.0
    if channels == 1:
        # Convert to grayscale if model expects 1 channel
        arr = arr.mean(axis=-1, keepdims=True)
    # Add batch dimension
    arr = np.expand_dims(arr, axis=0)
    return arr


def to_probabilities(pred):
    """Ensure output is probabilities (apply softmax if needed)."""
    pred = np.array(pred)
    if pred.ndim == 2:
        pred = pred[0]
    # If sum is ~1, assume already probabilities
    s = float(np.sum(pred))
    if 0.95 <= s <= 1.05:
        probs = pred
    else:
        # apply softmax
        e = np.exp(pred - np.max(pred))
        probs = e / np.sum(e)
    return probs


@app.route('/health', methods=['GET'])
def health():
    return jsonify({"status": "ok"})


# Tambahkan header CORS manual agar frontend di http://localhost:3000 dapat mengakses API
@app.after_request
def add_cors_headers(response):
    origin = request.headers.get('Origin', '')
    allowed = {
        'http://localhost:3000', 'http://127.0.0.1:3000',
        'http://localhost:3002', 'http://127.0.0.1:3002'
    }
    if origin in allowed:
        response.headers['Access-Control-Allow-Origin'] = origin
    else:
        # fallback dev origin
        response.headers['Access-Control-Allow-Origin'] = 'http://localhost:3002'
    response.headers['Access-Control-Allow-Headers'] = 'Content-Type'
    response.headers['Access-Control-Allow-Methods'] = 'GET, POST, OPTIONS'
    return response

# Pada route /predict, tangani preflight OPTIONS
@app.route('/predict', methods=['POST', 'OPTIONS'])
def predict():
    if request.method == 'OPTIONS':
        return ('', 204)
    try:
        if 'image' not in request.files:
            return jsonify({"success": False, "error": "Tidak ada file 'image' di form-data."}), 400
        file = request.files['image']
        species = request.form.get('species', '').strip().lower()
        if species not in MODEL_PATHS:
            return jsonify({"success": False, "error": "Parameter 'species' wajib dan harus salah satu dari: kelapa, jagung, pisang."}), 400
        # Load image
        img_bytes = file.read()
        img = Image.open(io.BytesIO(img_bytes))
        # Load model and classes
        model = load_model(species)
        class_names = get_class_names(species)
        # Preprocess and predict
        arr = preprocess_image(img, model)
        pred = model.predict(arr)
        probs = to_probabilities(pred)
        # Ensure class_names length matches
        n_classes = len(probs)
        if len(class_names) != n_classes:
            # If mismatch, fallback to numeric labels
            class_names = [f"Class {i}" for i in range(n_classes)]
        # Top-1
        idx = int(np.argmax(probs))
        predicted_class = class_names[idx]
        confidence = float(probs[idx])
        # Top-3
        # Ambil top-3 prediksi
        top3_idx = np.argsort(probs)[::-1][:3]
        top3 = [
            { 'class': class_names[int(i)], 'confidence': float(probs[int(i)]) }
            for i in top3_idx
        ]
    
        # Hitung rekomendasi pengobatan via knowledge graph (gunakan species yang dikirim user)
        treatment = compute_treatment(species, predicted_class, top3)
    
        return jsonify({
            'predicted_class': predicted_class,
            'confidence': confidence,
            'top3': top3,
            'species': species,
            'treatment': treatment
        })
        return jsonify({
            "success": True,
            "predicted_class": predicted_class,
            "confidence": confidence,
            "top3": top3,
            "detected_species": species
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


# --- KNOWLEDGE GRAPH SARAN PENGOBATAN ---
# Struktur: {JENIS_TANAMAN: {NAMA_PENYAKIT: [SARAN_PENGOBATAN]}}
KNOWLEDGE_GRAPH = {
    # KELAPA
    'kelapa': {
        'CCI_Caterpillars': [
            "1. Biologis: Lepaskan musuh alami (predator) seperti tawon parasitoid.",
            "2. Mekanis: Pangkas dan bakar pelepah daun yang terdapat sarang ulat.",
            "3. Insektisida: Jika wabah parah, injeksi batang dengan insektisida sistemik."
        ],
        'CCI_Leaflets': [
            "1. Pembersihan: Potong anak daun yang memiliki bercak abu-abu (Grey Leaf Spot).",
            "2. Nutrisi: Berikan pupuk Kalium (K) dan Magnesium (Mg) untuk memperkuat daun.",
            "3. Semprotan: Aplikasi fungisida tembaga/Bordeaux mixture pada tajuk daun."
        ],
        'Healthy_Leaves': [
            "Daun Sehat. Pertahankan kebersihan mahkota pohon dan pemupukan rutin."
        ],
        'WCLWD_DryingofLeaflets': [
            "1. Manajemen Gejala: Potong daun-daun tua yang mengering untuk mengurangi beban tanaman.",
            "2. Irigasi: Pastikan tanaman mendapat air cukup, gejala ini sering memburuk saat stres air.",
            "3. Observasi: Pantau ketat, ini bisa jadi gejala awal layu fatal."
        ],
        'WCLWD_Flaccidity': [
            "1. Kondisi Kritis: Kelayuan pelepah (flaccidity) menandakan gangguan transportasi air parah.",
            "2. Bongkar: Jika pucuk sudah busuk/jatuh, segera tebang pohon untuk memutus siklus penyakit.",
            "3. Vektor: Kendalikan serangga vektor (planthopper) di sekitar kebun."
        ],
        'WCLWD_Yellowing': [
            "1. Pemberian Antibiotik: Di beberapa kasus, injeksi antibiotik (Oxytetracycline) bisa memperlambat gejala (konsultasi ahli).",
            "2. Nutrisi Mikro: Berikan dosis tinggi pupuk kandang dan mikronutrien.",
            "3. Eradikasi: Jika pohon tidak merespons perawatan, musnahkan."
        ]
    },
    # JAGUNG
    'jagung': {
        'daun sehat': [
            "Tanaman Sehat. Lanjutkan pemupukan berimbang."
        ],
        'bercak daun': [
            "1. Rotasi: Jangan tanam jagung terus menerus di lahan yang sama.",
            "2. Fungisida: Semprot fungisida (Mancozeb) saat bercak pertama muncul.",
            "3. Sanitasi: Bersihkan sisa tanaman pasca panen."
        ],
        'hawar daun': [
            "1. Varietas: Gunakan benih tahan hawar (Northern Corn Leaf Blight).",
            "2. Waktu: Tanam serentak untuk memutus siklus hidup jamur.",
            "3. Kimiawi: Aplikasikan fungisida sistemik jika serangan mengenai daun tongkol."
        ],
        'karat daun': [
            "1. Monitoring: Biasanya tidak perlu tindakan jika serangan terjadi jelang panen.",
            "2. Fungisida: Jika menyerang daun muda, gunakan fungisida Difenoconazole.",
            "3. Nutrisi: Pastikan tanaman tidak kekurangan unsur hara."
        ]
    },
    # PISANG (versi lowercase sesuai spesifikasi pengguna)
    'pisang': {
        'banana black sigatoka disease': [
            "1. De-leafing: Potong daun yang memiliki garis-garis hitam/coklat dan bakar.",
            "2. Fungisida: Semprotkan fungisida sistemik (misal Difenoconazole) dan kontak secara bergantian.",
            "3. Drainase: Kurangi kelembapan kebun dengan memperbaiki saluran air."
        ],
        'banana bract mosaic virus disease': [
            "1. Eradikasi: Virus ini tidak ada obatnya. Cabut dan musnahkan tanaman yang terinfeksi segera.",
            "2. Kendalikan Vektor: Basmi kutu daun (Aphid) pembawa virus dengan insektisida.",
            "3. Bibit Sehat: Pastikan bibit selanjutnya bersertifikat bebas virus."
        ],
        'banana healthy leaf': [
            "Tanaman Sehat. Lanjutkan perawatan rutin, pemupukan NPK, dan sanitasi lahan."
        ],
        'banana insect pest disease': [
            "1. Identifikasi: Cek jenis hama (Ulat penggulung daun atau Kumbang).",
            "2. Insektisida: Gunakan insektisida kontak atau lambung yang sesuai dengan jenis hama.",
            "3. Jebakan: Pasang perangkap feromon untuk mengurangi populasi hama dewasa."
        ],
        'banana moko disease': [
            "1. Sterilisasi Alat: Penyakit bakteri ini menular lewat alat potong. Cuci parang dengan disinfektan/pemutih.",
            "2. Pemusnahan: Matikan pohon dengan herbisida atau bongkar hingga ke akar, lalu bakar.",
            "3. Karantina: Jangan tanam pisang di lubang yang sama minimal selama 12-18 bulan."
        ],
        'banana panama disease': [
            "1. Karantina Ketat: Jamur Fusarium hidup di tanah puluhan tahun. Isolasi area terinfeksi.",
            "2. Bio-Agent: Aplikasikan Trichoderma sp. dan Pseudomonas fluorescens di tanah untuk menekan jamur.",
            "3. Varietas: Ganti dengan varietas pisang yang resisten (misal Cavendish GCTCV-219)."
        ],
        'banana yellow sigatoka disiase': [
            "1. Sanitasi: Buang daun yang menguning agar spora tidak menyebar ke daun muda.",
            "2. Fungisida: Gunakan fungisida berbahan aktif Mancozeb atau Chlorothalonil.",
            "3. Jarak Tanam: Jangan tanam terlalu rapat agar sirkulasi udara lancar."
        ]
    }
}

# Alias label untuk JAGUNG agar lookup robust terhadap perbedaan kapitalisasi/penulisan
JAGUNG_ALIASES = {
    'daun sehat': ['Daun Sehat'],
    'bercak daun': ['Bercak Daun'],
    'hawar daun': ['Hawar Daun'],
    'karat daun': ['Karat Daun']
}

def _canonicalize_jagung(cls_name: str) -> str:
    """Kembalikan kunci canonical (lowercase) untuk penyakit jagung.
    Mendukung variasi kapitalisasi/penulisan lewat JAGUNG_ALIASES.
    """
    if not cls_name:
        return ''
    lc = cls_name.strip().lower()
    if lc in KNOWLEDGE_GRAPH.get('jagung', {}):
        return lc
    for canon, variants in JAGUNG_ALIASES.items():
        for v in variants:
            if lc == v.strip().lower():
                return canon
    return lc

# Alias label untuk PISANG agar lookup robust terhadap perbedaan kapitalisasi/penulisan
PISANG_ALIASES = {
    'banana healthy leaf': ['Banana Healthy Leaf'],
    'banana black sigatoka disease': ['Banana Black Sigatoka Disease'],
    'banana yellow sigatoka disiase': ['Banana Yellow Sigatoka Disease'],
    'banana panama disease': ['Banana Panama Disease'],
    'banana moko disease': ['Banana Moko Disease'],
    'banana bract mosaic virus disease': ['Banana Bract Mosaic Virus Disease'],
    'banana insect pest disease': ['Banana Insect Pest Disease']
}

def _canonicalize_pisang(cls_name: str) -> str:
    """Kembalikan kunci canonical (lowercase) untuk penyakit pisang.
    Mendukung variasi kapitalisasi/penulisan lewat PISANG_ALIASES.
    """
    if not cls_name:
        return ''
    lc = cls_name.strip().lower()
    # Jika sudah canonical
    if lc in KNOWLEDGE_GRAPH.get('pisang', {}):
        return lc
    # Cocokkan terhadap daftar alias
    for canon, variants in PISANG_ALIASES.items():
        for v in variants:
            if lc == v.strip().lower():
                return canon
    # Default: gunakan lowercase apa adanya
    return lc


def _banana_automata(predicted_class: str, confidence: float, actions: list) -> dict:
    """Bangun DFA sederhana untuk alur pengobatan penyakit pisang.
    - State START
    - Serangkaian state STEP_i untuk setiap tindakan yang direkomendasikan
    - State END
    - Cabang verifikasi bila confidence rendah (< threshold)
    Output: { 'nodes': [...], 'edges': [...] }
    """
    nodes = []
    edges = []

    # Tetapkan ambang kepercayaan
    threshold = 0.6

    # Normalisasi daftar tindakan menjadi list (jika string)
    if isinstance(actions, str):
        step_texts = [line.strip() for line in actions.split('\n') if line.strip()]
    else:
        step_texts = list(actions or [])

    # Buat state START
    start_id = f"B_START_{predicted_class}"
    nodes.append({'id': start_id, 'type': 'automata_state', 'label': 'Start', 'explanation': f'Mulai alur tindakan untuk pisang - {predicted_class}.'})

    # Opsional: state verifikasi bila confidence rendah
    verify_id = f"B_VERIFY_{predicted_class}"
    if confidence < threshold:
        nodes.append({'id': verify_id, 'type': 'automata_state', 'label': 'Verifikasi Diagnosis', 'explanation': f'Perlu verifikasi karena confidence rendah ({confidence:.2f} < {threshold}).'})
        edges.append({'from': start_id, 'to': verify_id, 'type': 'transition', 'condition': f'confidence<{threshold}', 'explanation': 'Transisi ke verifikasi ketika kepercayaan rendah.'})
    
    # Buat state langkah demi langkah
    step_ids = []
    for i, txt in enumerate(step_texts, start=1):
        sid = f"B_STEP_{i}_{predicted_class}"
        step_ids.append(sid)
        nodes.append({'id': sid, 'type': 'automata_state', 'label': f'Step {i}: {txt}', 'explanation': f'Langkah ke-{i}: {txt}'})
        # Transisi berurutan akan diisi setelah loop

    # Jika ada setidaknya satu langkah, hubungkan START -> STEP_1
    if step_ids:
        # Bila confidence rendah, lanjutkan dari VERIFY -> STEP_1
        if confidence < threshold:
            edges.append({'from': verify_id, 'to': step_ids[0], 'type': 'transition', 'condition': 'after_verification'})
        else:
            edges.append({'from': start_id, 'to': step_ids[0], 'type': 'transition', 'condition': f'confidence>={threshold}'})

    # Hubungkan STEP_i -> STEP_{i+1}
    for a, b in zip(step_ids, step_ids[1:]):
        edges.append({'from': a, 'to': b, 'type': 'transition', 'explanation': 'Transisi antar langkah tindakan.'})

    # State END
    end_id = f"B_END_{predicted_class}"
    nodes.append({'id': end_id, 'type': 'automata_state', 'label': 'Selesai', 'explanation': 'Akhir alur tindakan.'})
    if step_ids:
        edges.append({'from': step_ids[-1], 'to': end_id, 'type': 'transition', 'explanation': 'Transisi dari langkah terakhir ke akhir.'})
    else:
        # Jika tidak ada aksi, langsung END dari START
        edges.append({'from': start_id, 'to': end_id, 'type': 'transition', 'explanation': 'Tidak ada tindakan; akhiri dari start.'})

    return {'nodes': nodes, 'edges': edges}


def _generic_automata(species: str, predicted_class: str, confidence: float, actions: list) -> dict:
    """Automata generik (DFA) untuk alur tindakan semua spesies.
    State: START -> (opsional VERIFY jika confidence rendah) -> STEP_1 -> ... -> END
    ID state bersifat netral: A_START_{species}_{predicted_class}, dst.
    """
    nodes = []
    edges = []
    threshold = 0.6

    # Normalisasi tindakan
    if isinstance(actions, str):
        step_texts = [line.strip() for line in actions.split('\n') if line.strip()]
    else:
        step_texts = list(actions or [])

    start_id = f"A_START_{species}_{predicted_class}"
    nodes.append({'id': start_id, 'type': 'automata_state', 'label': 'Start', 'explanation': f'Mulai alur tindakan untuk {species} - {predicted_class}.'})

    verify_id = f"A_VERIFY_{species}_{predicted_class}"
    if confidence < threshold:
        nodes.append({'id': verify_id, 'type': 'automata_state', 'label': 'Verifikasi Diagnosis', 'explanation': f'Perlu verifikasi karena confidence rendah ({confidence:.2f} < {threshold}).'})
        edges.append({'from': start_id, 'to': verify_id, 'type': 'transition', 'condition': f'confidence<{threshold}', 'explanation': 'Transisi ke verifikasi ketika kepercayaan rendah.'})

    step_ids = []
    for i, txt in enumerate(step_texts, start=1):
        sid = f"A_STEP_{i}_{species}_{predicted_class}"
        step_ids.append(sid)
        nodes.append({'id': sid, 'type': 'automata_state', 'label': f'Step {i}: {txt}', 'explanation': f'Langkah ke-{i}: {txt}'})

    if step_ids:
        if confidence < threshold:
            edges.append({'from': verify_id, 'to': step_ids[0], 'type': 'transition', 'condition': 'after_verification'})
        else:
            edges.append({'from': start_id, 'to': step_ids[0], 'type': 'transition', 'condition': f'confidence>={threshold}'})

    for a, b in zip(step_ids, step_ids[1:]):
        edges.append({'from': a, 'to': b, 'type': 'transition', 'explanation': 'Transisi antar langkah tindakan.'})

    # State END
    end_id = f"A_END_{species}_{predicted_class}"
    nodes.append({'id': end_id, 'type': 'automata_state', 'label': 'Selesai', 'explanation': 'Akhir alur tindakan.'})
    if step_ids:
        edges.append({'from': step_ids[-1], 'to': end_id, 'type': 'transition', 'explanation': 'Transisi dari langkah terakhir ke akhir.'})
    else:
        edges.append({'from': start_id, 'to': end_id, 'type': 'transition', 'explanation': 'Tidak ada tindakan; akhiri dari start.'})

    return {'nodes': nodes, 'edges': edges}


def compute_treatment(species: str, predicted_class: str, top3):
    """Bangun rekomendasi pengobatan berbasis graf dengan node relasi utama = species (input pertama user).
    Struktur graf:
    - Edge fakta: species -> predicted_class (penyakit terdeteksi)
    - Edge rekomendasi: predicted_class -> tindakan (actions)
    Alternatif dari top-3 tetap disajikan tanpa dijadikan edge utama (agar tidak menambah relasi non-fakta).
    """
    # Aksi utama untuk penyakit yang terdeteksi
    if species == 'pisang':
        canonical_key = _canonicalize_pisang(predicted_class)
        actions = KNOWLEDGE_GRAPH.get('pisang', {}).get(canonical_key, [])
    elif species == 'jagung':
        canonical_key = _canonicalize_jagung(predicted_class)
        actions = KNOWLEDGE_GRAPH.get('jagung', {}).get(canonical_key, [])
    else:
        actions = KNOWLEDGE_GRAPH.get(species, {}).get(predicted_class, [])

    # Ringkasan naratif untuk relasi fakta (gabungkan saran tindakan)
    disease_summary = " ".join(actions) if actions else None

    # Ambil confidence Top-1 untuk automata (jika ada)
    top1_conf = None
    if top3:
        for item in top3:
            if item.get('class') == predicted_class:
                try:
                    top1_conf = float(item.get('confidence'))
                except Exception:
                    top1_conf = None
                break

    # Edges: fakta (species -> penyakit) lalu rekomendasi (penyakit -> tindakan)
    edges = [{'from': species, 'to': predicted_class, 'type': 'fact', 'label': 'Fakta', 'explanation': (disease_summary or 'Relasi fakta: Tanaman → Penyakit terdeteksi'), 'confidence': top1_conf}] + \
            [{'from': predicted_class, 'to': act, 'type': 'recommend', 'label': 'Rekomendasi', 'explanation': act, 'order': i + 1} for i, act in enumerate(actions)]

    # Node relasi utama adalah species (input pertama dari user)
    relation_node = species

    # Susun alternatif dari top-3 (tanpa menambah edge utama agar tetap berbasis fakta)
    alternatives = []
    for item in (top3 or []):
        cls = item.get('class')
        if cls and cls != predicted_class:
            if species == 'pisang':
                alt_key = _canonicalize_pisang(cls)
                alt_actions = KNOWLEDGE_GRAPH.get('pisang', {}).get(alt_key, [])
            elif species == 'jagung':
                alt_key = _canonicalize_jagung(cls)
                alt_actions = KNOWLEDGE_GRAPH.get('jagung', {}).get(alt_key, [])
            else:
                alt_actions = KNOWLEDGE_GRAPH.get(species, {}).get(cls, [])
            if alt_actions:
                alternatives.append({
                    'class': cls,
                    'confidence': float(item.get('confidence', 0.0)),
                    'actions': alt_actions
                })

    # Daftar nodes eksplisit untuk visualisasi
    nodes = [
        {'id': species, 'type': 'plant', 'label': species, 'explanation': 'Node tanaman (input utama)'},
        {'id': predicted_class, 'type': 'disease', 'label': predicted_class, 'explanation': 'Node penyakit terdeteksi dari model'}
    ] + [
        {'id': act, 'type': 'action', 'label': act, 'explanation': act} for act in actions
    ]
    # Tambahkan nodes untuk alternatif disease dan tindakan
    for alt in alternatives:
        alt_cls = alt.get('class')
        if alt_cls and not any(n.get('id') == alt_cls for n in nodes):
            nodes.append({'id': alt_cls, 'type': 'disease', 'label': alt_cls, 'explanation': 'Alternatif penyakit (top-3)'})
        for act in alt.get('actions', []):
            if not any(n.get('id') == act for n in nodes):
                nodes.append({'id': act, 'type': 'action', 'label': act, 'explanation': act})

    # Automata: pisang pakai automata khusus; spesies lain pakai automata generik
    automata = None
    # Di compute_treatment: bangun automata untuk semua spesies jika ada actions
    automata = None
    if actions:
        auto_conf = top1_conf if top1_conf is not None else 1.0
        if species == 'pisang':
            automata = _banana_automata(predicted_class, auto_conf, actions)
        else:
            automata = _generic_automata(species, predicted_class, auto_conf, actions)
        nodes = nodes + automata['nodes']
        edges = edges + automata['edges']

    # Integrasikan edges alternatif dengan narasi tindakan
    alt_edges = []
    for alt in alternatives:
        alt_cls = alt.get('class')
        alt_conf = alt.get('confidence')
        # Ringkasan naratif untuk relasi fakta alternatif
        alt_summary = " ".join(alt.get('actions', [])) if alt.get('actions') else None
        if alt_cls:
            alt_edges.append({'from': species, 'to': alt_cls, 'type': 'fact_alternative', 'label': 'Fakta Alternatif', 'explanation': (alt_summary or 'Tanaman → Penyakit alternatif dari top-3'), 'confidence': alt_conf})
            for i, act in enumerate(alt.get('actions', [])):
                alt_edges.append({'from': alt_cls, 'to': act, 'type': 'recommend_alternative', 'label': 'Rekomendasi Alternatif', 'explanation': act, 'order': i + 1, 'confidence': alt_conf})
    edges = edges + alt_edges

    # Tambahkan field eksplisit untuk knowledge_edges (alias edges) agar mudah dipakai frontend
    knowledge_edges = edges

    return {
        'primary': actions,
        'alternatives': alternatives,
        'edges': edges,
        'knowledge_edges': knowledge_edges,
        'relation_node': relation_node,
        'nodes': nodes,
        'automata': automata
    }

# Pastikan blok __main__ berada di PALING BAWAH setelah semua fungsi dan konstanta didefinisikan
@app.route('/', methods=['GET'])
def index_root():
    return send_from_directory(os.path.dirname(os.path.abspath(__file__)), 'index.html')

@app.route('/index.html', methods=['GET'])
def index_html():
    return send_from_directory(os.path.dirname(os.path.abspath(__file__)), 'index.html')

@app.route('/script.js', methods=['GET'])
def script_js():
    return send_from_directory(os.path.dirname(os.path.abspath(__file__)), 'script.js')

@app.route('/styles.css', methods=['GET'])
def styles_css():
    return send_from_directory(os.path.dirname(os.path.abspath(__file__)), 'styles.css')

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5050))
    app.run(host='127.0.0.1', port=port)

# Fallback untuk DTypePolicy dari keras (Keras 3)
try:
    from keras.mixed_precision import DTypePolicy as KerasDTypePolicy  # type: ignore
except Exception:
    try:
        import keras  # type: ignore
        KerasDTypePolicy = getattr(keras, 'DTypePolicy', None)
    except Exception:
        KerasDTypePolicy = None

# Tambah kelas kompatibilitas untuk DTypePolicy agar deserialisasi model .h5 tidak gagal
class DummyDTypePolicy:
    @staticmethod
    def from_config(config):
        name = (config or {}).get('name', 'float32')
        try:
            import tensorflow as tf  # late import untuk safety
            return tf.keras.mixed_precision.Policy(name)
        except Exception:
            return None

# Jika tf.keras tidak menyediakan DTypePolicy, gunakan dari keras bila tersedia
if 'DTypePolicyClass' in globals():
    if DTypePolicyClass is None and KerasDTypePolicy is not None:
        DTypePolicyClass = KerasDTypePolicy
else:
    DTypePolicyClass = KerasDTypePolicy