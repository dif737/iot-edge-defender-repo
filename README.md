# IoT-Edge Defender

Détection par paquet de trois attaques DDoS (ICMP, TCP, UDP) et du trafic normal sur Edge-IIoTset.
Baseline Random Forest, MLP et CNN-1D, export ONNX, dashboard Streamlit avec journal d'audit.

Projet du module *IA pour la Cybersécurité*, EMSI, 2026-2027.
Ayoub Dif et Mohamed Saidi (5CIRG2), encadrés par Pr. Idriss Moumen.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dif737/iot-edge-defender-repo/blob/main/IoT_Edge_Defender_v2_A.D_M.S.ipynb)

## 1. Installation

Prérequis : Python 3.10+ (testé sous Colab / Python 3.13) et Git. Le dataset complet n'est **pas** nécessaire pour la démo.

```bash
git clone https://github.com/dif737/iot-edge-defender-repo.git
cd iot-edge-defender-repo
python -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Lancer le dashboard

```bash
streamlit run app.py
# Si exécuté hors du dossier Drive :
# IOT_DIR=/content/drive/MyDrive/iot-edge-defender-edgeiiotset streamlit run app.py
```

Ouvrir `http://localhost:8501`, puis charger un CSV contenant les 15 colonnes du modèle
(par exemple `v2/artifacts/demo_test_batch.csv` ou `v2/artifacts/demo_unseen.csv`).

## 3. Lancer les tests

```bash
pytest -q tests
```

## 4. Données

- Source : https://www.kaggle.com/datasets/mohamedamineferrag/edgeiiotset-cyber-security-dataset-of-iot-iiot
- Conditions d'utilisation annoncées par les auteurs : usage libre pour la recherche académique ;
  usage commercial soumis à l'accord du Dr Mohamed Amine Ferrag. Voir aussi
  https://ieee-dataport.org/documents/edge-iiotset-new-comprehensive-realistic-cyber-security-dataset-iot-and-iiot-applications
- Les données brutes et `data/external/test.csv` (332 Mo, hors limite GitHub de 100 Mo) ne sont pas
  redistribuées dans ce dépôt ; ils restent hébergés sur Google Drive (`/content/drive/MyDrive/iot-edge-defender-edgeiiotset`).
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

### Préparation et évaluation externe
Les scripts `preprocessing.py` et `evaluate_external.py` sont fournis à la racine du dépôt.
Pour l'évaluation externe sur le fichier complet, pointer vers `data/external/test.csv` depuis Google Drive.

## 5. Réentraînement
Le notebook `IoT_Edge_Defender_v2_A.D_M.S.ipynb` est prévu pour Google Colab (`pip install -r requirements.txt`).
Adapter le chemin du projet (`IOT_DIR`) si nécessaire.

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
