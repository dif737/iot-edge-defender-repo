# IoT-Edge Defender

Détection par paquet de trois attaques DDoS (ICMP, TCP, UDP) et du trafic normal sur Edge-IIoTset.
Baseline Random Forest, MLP et CNN-1D, export ONNX, dashboard Streamlit avec journal d'audit.

Projet du module *IA pour la Cybersécurité*, EMSI, 2026-2027.
Ayoub Dif et Mohamed Saidi (5CIRG2), encadrés par Pr. Idriss Mimoun.

## 1. Installation

Prérequis : Python 3.13 et Git. Le dataset complet n'est **pas** nécessaire pour la démo.

```bash
git clone <URL-du-depot>
cd iot-edge-defender
python -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Lancer le dashboard

```bash
bash scripts/run_app.sh            # Windows : scripts\run_app.bat
```

Ouvrir http://localhost:8501, puis charger un CSV contenant les 15 colonnes du modèle
(par exemple `tests/data/sample_synthetic.csv`).

## 3. Lancer les tests

```bash
pytest -q tests
```

## 4. Données

- Source : https://www.kaggle.com/datasets/mohamedamineferrag/edgeiiotset-cyber-security-dataset-of-iot-iiot
- Conditions d'utilisation annoncées par les auteurs : usage libre pour la recherche académique ;
  usage commercial soumis à l'accord du Dr Mohamed Amine Ferrag. Voir aussi
  https://ieee-dataport.org/documents/edge-iiotset-new-comprehensive-realistic-cyber-security-dataset-iot-and-iiot-applications
- Les données brutes ne sont pas redistribuées dans ce dépôt.
- Citation : M. A. Ferrag, O. Friha, D. Hamouda, L. Maglaras, H. Janicke, "Edge-IIoTset",
  IEEE Access, vol. 10, p. 40281-40306, 2022.

### Schéma
CSV, une ligne par paquet, noms de champs tshark. Label : `Attack_type`
(`DDoS_ICMP`, `DDoS_TCP`, `DDoS_UDP`, `Normal`). Variables d'entrée (numériques) :

`arp.opcode`, `arp.hw.size`, `tcp.connection.fin`, `tcp.connection.rst`, `tcp.connection.syn`,
`tcp.connection.synack`, `tcp.flags.ack`, `tcp.len`, `dns.qry.name`, `mqtt.conflag.cleansess`,
`mqtt.len`, `mqtt.msgtype`, `mqtt.proto_len`, `mqtt.topic_len`, `mqtt.ver`

### Partition
Split temporel à l'intérieur de chaque fichier de capture (`temporal_split`, dans `preprocessing.py`),
avec une marge écartée entre les ensembles. Le scaler est ajusté sur le train uniquement.

| Ensemble | DDoS_ICMP | DDoS_TCP | DDoS_UDP | Normal |
|---|---|---|---|---|
| train | 13947 | 14038 | 13977 | 12578 |
| val | 2845 | 2940 | 2947 | 2597 |
| test | 3009 | 2827 | 2884 | 2639 |

### Préparation
Télécharger et décompresser le dataset dans `data/raw/`, puis :

```bash
python scripts/prepare_data.py --raw data/raw --out v2/processed_rebuilt
```

## 5. Réentraînement
Le notebook `notebooks/IoT_Edge_Defender_v2.ipynb` est prévu pour Google Colab
(`pip install -r requirements-train.txt`). Adapter le chemin du projet (variable `IOT_DIR`).

## 6. Résultats et limites

| Modèle | Macro-F1 (test) | Taille (KiB) |
|---|---|---|
| Random Forest (baseline) | 0.7309 | 399.6 |
| CNN-1D ONNX optimisé (déployé) | 0.7309 | 27.8 |
| CNN-1D INT8 statique | 0.6006 | 22.1 |
| CNN-1D INT8 dynamique | 0.3773 | 18.4 |

- 96,86 % des vecteurs de test existent déjà dans le train : la généralisation n'est pas démontrée.
- Recall DDoS_UDP : 0,1238 (confondu avec DDoS_ICMP).
- Sur 125 paquets normaux jamais utilisés, 110 sont classés DDoS_UDP.
- Raspberry Pi non testé.
