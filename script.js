// script.js
(function(){
  // Base URL backend API Flask
  const API_BASE = window.location.origin;
  
  // --- Variabel Elemen HTML Asli ---
  const dropzone = document.getElementById('dropzone');
  const fileInput = document.getElementById('fileInput');
  const browseBtn = document.getElementById('browseBtn');
  const predictBtn = document.getElementById('predictBtn');
  const previewImg = document.getElementById('previewImg');
  const spinner = document.getElementById('spinner');
  const resultSection = document.getElementById('resultSection');
  const predClassEl = document.getElementById('predClass');
  const confEl = document.getElementById('confidence');
  const top3El = document.getElementById('top3');
  const top3ListEl = document.getElementById('top3List');
  const speciesSelect = document.getElementById('speciesSelect'); 
  const predSpeciesEl = document.getElementById('predSpecies');
  
  // --- Variabel Elemen Tambahan untuk Logika Pilihan Tanaman ---
  const uploadForm = document.getElementById('uploadForm'); 
  const plantButtons = document.querySelectorAll('.plant-button'); 
  const selectedPlantNameEl = document.getElementById('selectedPlantName'); 
  
  let selectedFile = null;

  // --- Event Listener untuk Tombol Tanaman ---
  plantButtons.forEach(button => {
    button.addEventListener('click', () => {
      const plant = button.getAttribute('data-plant');
      selectPlant(plant);
    });
  });
  
  function selectPlant(plant){
    if (!speciesSelect) return;
    speciesSelect.value = plant;
    if (selectedPlantNameEl) selectedPlantNameEl.textContent = plant.charAt(0).toUpperCase() + plant.slice(1);
    uploadForm.classList.remove('hidden');
    resetResult();
  }

  // Drag & Drop dan Browse
  dropzone.addEventListener('dragover', (e) => { e.preventDefault(); dropzone.classList.add('dragover'); });
  dropzone.addEventListener('dragleave', () => { dropzone.classList.remove('dragover'); });
  dropzone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropzone.classList.remove('dragover');
    if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0]){
      selectedFile = e.dataTransfer.files[0];
      previewImg.src = URL.createObjectURL(selectedFile);
      previewImg.style.display = 'block';
    }
  });
  browseBtn.addEventListener('click', () => fileInput.click());
  fileInput.addEventListener('change', (e) => {
    if (e.target.files && e.target.files[0]){
      selectedFile = e.target.files[0];
      previewImg.src = URL.createObjectURL(selectedFile);
      previewImg.style.display = 'block';
    }
  });

  // --- KODE ASLI (Fungsi Reset Hasil) ---
  function resetResult(){
    resultSection.hidden = true;
    predClassEl.textContent = '-';
    confEl.textContent = '-';
    if (predSpeciesEl) predSpeciesEl.textContent = '-';
    top3El.hidden = true;
    top3ListEl.innerHTML = '';
    
    // Tambahan reset tampilan gambar saat tanaman baru dipilih
    previewImg.src = '#';
    previewImg.style.display = 'none';
    // Ubah: tombol tetap bisa diklik, akan menampilkan pesan jika gambar belum dipilih
    predictBtn.disabled = false;
    selectedFile = null;
  }

  // Klik Prediksi
  predictBtn.addEventListener('click', async () => {
    try {
      // Validasi gambar dipilih
      if (!selectedFile) {
        alert('Silakan pilih/unggah gambar terlebih dahulu.');
        return;
      }
      predictBtn.disabled = true;
      spinner.style.display = 'inline-block';

      const species = speciesSelect ? speciesSelect.value : '';
      const formData = new FormData();
      formData.append('species', species);
      formData.append('image', selectedFile);

      const res = await fetch(`/predict`, {
        method: 'POST',
        body: formData
      });
      const treatmentContainer = document.createElement('div');
      treatmentContainer.id = 'treatmentContainer';
      const resultCard = document.querySelector('#resultSection .card');
      if (resultCard) {
        const hr = resultCard.querySelector('hr');
        hr.insertAdjacentElement('afterend', treatmentContainer);
      }
  
      function renderTreatment(treatment, relationLabel){
        if(!treatmentContainer) return;
        treatmentContainer.innerHTML = '';

        const title = document.createElement('h3');
        title.textContent = 'Saran Pengobatan';
        treatmentContainer.appendChild(title);

        // Tampilkan penyakit terdeteksi (satu label saja)
        const relTitle = document.createElement('h4');
        relTitle.textContent = 'Penyakit Terdeteksi:';
        treatmentContainer.appendChild(relTitle);

        const relNode = document.createElement('p');
        const relText = relationLabel || (treatment && treatment.relation_node) || '-';
        relNode.textContent = relText;
        treatmentContainer.appendChild(relNode);

        // Tampilkan satu set saran tindakan (tanpa alternatif untuk menghindari duplikasi)
        const primaryTitle = document.createElement('h4');
        primaryTitle.textContent = 'Saran Tindakan:';
        treatmentContainer.appendChild(primaryTitle);

        // Dedup tindakan jika ada yang sama
        const uniqueActs = [];
        (treatment.primary || []).forEach(act => {
          if (uniqueActs.indexOf(act) === -1) uniqueActs.push(act);
        });

        const ul = document.createElement('ul');
        uniqueActs.forEach(act => {
          const li = document.createElement('li');
          li.textContent = act;
          ul.appendChild(li);
        });
        treatmentContainer.appendChild(ul);

        // --- Relasi Node: tampilkan Top-N (prioritas yang terkait penyakit) ---
        const TOP_N_EDGES = 3; // ubah angka ini jika ingin lebih banyak/lebih sedikit
        const edgesRaw = Array.isArray(treatment.edges) ? treatment.edges : (Array.isArray(treatment.knowledge_edges) ? treatment.knowledge_edges : []);
        const seenEdges = new Set();
        const edgesDedup = edgesRaw.filter(e => {
          if (!e || !e.from || !e.to) return false;
          const key = `${e.from}→${e.to}#${e.type || ''}`;
          if (seenEdges.has(key)) return false;
          seenEdges.add(key);
          return true;
        });
        const scoreOf = (e) => {
          const s = typeof e?.confidence === 'number' ? e.confidence
                    : typeof e?.score === 'number' ? e.score
                    : typeof e?.weight === 'number' ? e.weight
                    : typeof e?.probability === 'number' ? e.probability
                    : 0;
          return isNaN(s) ? 0 : s;
        };
        const relatedEdges = edgesDedup.filter(e => e && (e.from === relText || e.to === relText));
        const pool = relatedEdges.length ? relatedEdges : edgesDedup;
        const selectedEdges = pool.slice().sort((a,b) => scoreOf(b) - scoreOf(a)).slice(0, TOP_N_EDGES);

        if (selectedEdges.length){
          const edgeTitle = document.createElement('h4');
          edgeTitle.textContent = `Relasi Node (Top ${selectedEdges.length}):`;
          treatmentContainer.appendChild(edgeTitle);

          const edgeList = document.createElement('ul');
          selectedEdges.forEach(e => {
            const li = document.createElement('li');
            const typeLabel = e.type ? ` (${e.type})` : '';
            const sVal = scoreOf(e);
            const scoreLabel = sVal ? ` [skor: ${(sVal * 100).toFixed(2)}%]` : '';
            li.textContent = `${e.from} → ${e.to}${typeLabel}${scoreLabel}`;
            // Tampilkan penjelasan (explanation) dari backend agar relasi node memuat narasi pengobatan
            if (e.explanation) {
              const exp = document.createElement('div');
              exp.className = 'edge-explanation';
              exp.textContent = `${e.explanation}`;
              li.appendChild(exp);
            }
            edgeList.appendChild(li);
          });
          treatmentContainer.appendChild(edgeList);
        }

        // --- Node Graf: gabungkan node dari relasi-relasi terpilih + node penyakit ---
        const byId = new Map();
        if (Array.isArray(treatment.nodes)){
          treatment.nodes.forEach(n => { if (n && n.id) byId.set(n.id, n); });
        }
        const nodesPreferred = [];
        if (relText && relText !== '-'){
          nodesPreferred.push(byId.get(relText) || { id: relText, type: 'disease' });
        }
        selectedEdges.forEach(e => {
          const nFrom = byId.get(e.from) || { id: e.from, type: (byId.get(e.from)?.type) || 'node' };
          const nTo = byId.get(e.to) || { id: e.to, type: (byId.get(e.to)?.type) || 'node' };
          nodesPreferred.push(nFrom, nTo);
        });

        const seenNodeIds = new Set();
        const nodesDedup = [];
        nodesPreferred.forEach(n => {
          if (!n || !n.id) return;
          if (seenNodeIds.has(n.id)) return;
          seenNodeIds.add(n.id);
          nodesDedup.push(n);
        });
        if (nodesDedup.length){
          const nodesTitle = document.createElement('h4');
          nodesTitle.textContent = 'Node Graf (Relasi Terpilih):';
          treatmentContainer.appendChild(nodesTitle);

          const nodeList = document.createElement('ul');
          nodesDedup.forEach(n => {
            const li = document.createElement('li');
            li.textContent = `${n.type === 'disease' ? '[Penyakit]' : n.type === 'action' ? '[Tindakan]' : n.type ? `[${n.type}]` : '[Node]'} ${n.id}`;
            nodeList.appendChild(li);
          });
          treatmentContainer.appendChild(nodeList);
        }
      }




      const data = await res.json();
      spinner.style.display = 'none';
      predictBtn.disabled = false;
  
      if (res.ok === false) {
        alert(data.error || 'Terjadi kesalahan saat memprediksi.');
        return;
      }
  
      const confPct = (data.confidence * 100).toFixed(2) + '%';
      predClassEl.textContent = data.predicted_class;
      confEl.textContent = confPct;
      if (predSpeciesEl && data.species){
        predSpeciesEl.textContent = data.species;
      }
  
      if(Array.isArray(data.top3) && data.top3.length){
        top3ListEl.innerHTML = '';
        data.top3.forEach(item => {
          const li = document.createElement('li');
          li.textContent = `${item.class} — ${(item.confidence * 100).toFixed(2)}%`;
          top3ListEl.appendChild(li);
        });
        top3El.hidden = false;
      } else {
        top3El.hidden = true;
      }
  
      // Render treatment dari backend + label node relasi penyakit terdeteksi
      if (data.treatment) {
        renderTreatment(data.treatment, data.predicted_class);
      }
  
      resultSection.hidden = false;
    } catch(err){
      spinner.style.display = 'none';
      predictBtn.disabled = false;
      // Alert ini akan muncul sebelum backend siap
      alert('Gagal terhubung ke server: ' + err.message); 
    }
  });
})();