# V-JEPA 2.1 na ultrazvuku pľúc: segmentácia a klasifikácia

Výsledky dvoch modelov na dátach ultrazvuku pľúc (APVV_Lung):
- **segmentácia** 9 tried (experiment LUS-022),
- **klasifikácia** „je trieda na snímke?“ (experiment LUS-024), hlavne lung sliding present / absent / lung point.

## 1. Dáta

- Zdroj: Synology, archív **`revision_8.zip`**.
- Dáta boli doplnené:
  - Pôvodná tabuľka `frames_label_full_final_all.csv` neobsahuje anotácie, ktoré boli v CVAT nakreslené v režime *track*. Sú iba v surovom exporte CVAT (`cvat_project_raw_unzip/*/task_*/annotations.json`).
  - Skript `scripts/recover_cvat_tracks.py` tieto polygóny prevzal bez zmeny súradníc a vytvoril:
    - `frames_label_v2.csv` (pôvodná tabuľka + doplnené polygóny);
    - masky `video_masks_tracks/`.
  - Doplnené: +1 729 polygónov, +31 videí, +854 snímok.
  - Spolu po doplnení: **278 videí, 9 133 anotovaných snímok**, 9 tried.
- **Lung point nie je samostatná trieda.**
  - Lekári ho anotovali ako dva pásy na pleurálnej línii (present a absent).
  - Pri hodnotení: lung point = snímka, na ktorej je maska present aj absent (583 snímok, 16 videí).

## 2. Modely

Enkóder je v oboch prípadoch **V-JEPA 2.1 ViT-B/16, 384 px** (Meta, predtrénovaný na videu bez anotácií, váhy zmrazené).

| | Segmentácia (LUS-022) | Klasifikácia (LUS-024) |
|---|---|---|
| Úprava enkódera | LoRA rank 8 na qkv/proj vo všetkých 12 blokoch (0,44 M parametrov) | žiadna, enkóder úplne zmrazený |
| Za enkóderom | dekóder **DPT-lite** (3,4 M): výstupy blokov 2, 5, 8, 11 → spojenie rozlíšení → maska 384 × 384 pre 9 tried | **attentive probe** (7,1 M): 9 naučených dotazov (jeden na triedu) cez attention prejde všetky tokeny klipu z blokov 2, 5, 8, 11 → MLP → pravdepodobnosť triedy |
| Výstup | 9 masiek (sigmoid, multi-label) | 9 pravdepodobností (sigmoid, multi-label) |

**Vstup:**
- 32 po sebe idúcich snímok, anotovaná snímka v strede;
- výrez oblasti ultrazvuku (okraj ×1,3), zmenšený na 384 × 384;
- šedotónový obraz skopírovaný do 3 kanálov, normalizácia ImageNet.

## 3. Trénovanie

| | Segmentácia | Klasifikácia |
|---|---|---|
| Loss | BCE + soft Dice | BCE |
| Optimalizátor | AdamW, weight decay 1e-4, OneCycle | AdamW, weight decay 0,01, OneCycle |
| Learning rate | dekóder 1e-3, LoRA 1e-4 | 5e-4 |
| Epochy / batch | 15 / 8 | 15 / 8 |
| Výber modelu | najlepší val macro Dice | najlepší val macro AUC |
| Hardvér, čas | 1× H200, ~2 h na fold | 1× H200, ~1 h na fold |

**Augmentácia** (iba trénovanie; rovnaká pre všetky snímky klipu aj masku):
- mierka výrezu ±15 %, posun ±8 %;
- jas ±10 %, kontrast ±20 %, gama;
- zrkadlenie vľavo-vpravo.

**Rozdelenie dát: 5-násobná krížová validácia podľa pacientov.**
- Videá sú zoskupené podľa čísla subjektu v názve súboru (107 skupín).
- Beh k: test = fold k (~20 %), validácia = fold k+1 (~20 %), trénovanie = ostatné 3 foldy (~60 %).
- Každá snímka je v teste práve raz. Výsledky nižšie sú spojené zo všetkých 5 testovacích foldov (9 133 snímok).
- Ktoré video bolo v ktorom behu v train / val / test: `splits/lus_cv5_folds.csv` (stĺpce `run0`–`run4`; `run<k>` zodpovedá váham `fold<k>`).

## 4. Výsledky

**Segmentácia:** macro Dice **0,488 ± 0,038** (priemer ± sd cez 5 foldov).

**Je trieda na snímke?**
- Segmentácia: áno, ak maska > 0,1 % plochy (≈ 150 px z 384 × 384).
- Klasifikácia: áno, ak pravdepodobnosť > 0,5.

| Trieda | Snímky s triedou | Videá | Seg. Dice | Seg. accuracy | Klas. accuracy | Seg. senzitivita | Klas. senzitivita | Klas. AUC |
|---|---|---|---|---|---|---|---|---|
| lung | 1 342 | 58 | 0,55 | 0,967 | 0,983 | 0,93 | 0,96 | 0,995 |
| spleen | 783 | 38 | 0,39 | 0,940 | 0,921 | 0,81 | 0,75 | 0,959 |
| liver | 839 | 40 | 0,63 | 0,947 | 0,931 | 0,94 | 0,57 | 0,959 |
| A-line | 1 301 | 47 | 0,32 | 0,899 | 0,874 | 0,53 | 0,33 | 0,849 |
| B-line | 490 | 42 | 0,35 | 0,922 | 0,944 | 0,80 | 0,29 | 0,902 |
| atelectasis | 379 | 18 | 0,41 | 0,936 | 0,987 | 0,90 | 0,84 | 0,992 |
| sliding absent | 1 725 | 48 | 0,48 | 0,869 | 0,879 | 0,70 | 0,54 | 0,886 |
| sliding present | 5 909 | 170 | 0,67 | 0,883 | 0,878 | 0,94 | 0,92 | 0,913 |
| pleural effusion | 367 | 18 | 0,58 | 0,984 | 0,988 | 0,81 | 0,81 | 0,994 |
| **priemer** | | | **0,49** | **0,927** | **0,932** | **0,82** | **0,67** | **0,939** |

- **Accuracy** = podiel snímok so správnou odpoveďou áno / nie.
- **Senzitivita** = TP / (TP + FN), podiel snímok s triedou, ktoré model našiel.
- Väčšina snímok danú triedu neobsahuje, preto je accuracy vysoká aj pri nízkej senzitivite.
- Triedy s 18 videami (atelectasis, effusion) majú výsledky s veľkou neistotou.

### Lung sliding: 4 kategórie

Riadky = anotácia, stĺpce = predikcia, % z riadku.

**Klasifikácia** (pravdepodobnosť > 0,5), accuracy **0,814**:

| anotácia \ predikcia | present | absent | lung point | nič |
|---|---|---|---|---|
| **present** (5 326) | **4 846 (91 %)** | 188 (4 %) | 124 (2 %) | 168 (3 %) |
| **absent** (1 142) | 238 (21 %) | **760 (67 %)** | 110 (10 %) | 34 (3 %) |
| **lung point** (583) | 428 (73 %) | 33 (6 %) | **37 (6 %)** | 85 (15 %) |
| **nič** (2 082) | 283 (14 %) | 1 (0 %) | 6 (0 %) | **1 792 (86 %)** |

**Segmentácia** (maska > 0,1 %), accuracy **0,786**:

| anotácia \ predikcia | present | absent | lung point | nič |
|---|---|---|---|---|
| **present** (5 326) | **4 501 (85 %)** | 61 (1 %) | 600 (11 %) | 164 (3 %) |
| **absent** (1 142) | 222 (19 %) | **721 (63 %)** | 180 (16 %) | 19 (2 %) |
| **lung point** (583) | 263 (45 %) | 116 (20 %) | **184 (32 %)** | 20 (3 %) |
| **nič** (2 082) | 306 (15 %) | 8 (0 %) | 0 (0 %) | **1 768 (85 %)** |

- Present a absent rozpozná klasifikácia o niečo lepšie (91 % / 67 % vs. 85 % / 63 %).
- Lung point rozpozná lepšie segmentácia (32 % vs. 6 %): môže na jednej snímke nakresliť oba pásy na rôznych miestach. Klasifikácia pri lung point väčšinou odpovie „present“.

## 5. Kde je čo

**Kód:** https://github.com/SDmYtRoH/jepa, priečinok `vjepa21/`.

| Čo | Kde |
|---|---|
| načítanie dát, model, trénovanie segmentácie | `vjepa_seg/data.py`, `vjepa_seg/model.py`, `vjepa_seg/train_seg.py` |
| trénovanie klasifikácie | `vjepa_seg/train_cls.py` |
| rýchly test natrénovaných váh | `vjepa_seg/evaluate_lus.py` |
| doplnenie dát z CVAT | `scripts/recover_cvat_tracks.py` |
| rozdelenie dát | `splits/lus_cv5_folds.csv` (čitateľné), `splits/patient_v2_cv5_fold<k>.json` (číta ich kód) |
| SLURM skripty (PERUN) | `jobs_perun/train_v2.slurm`, `jobs_perun/train_cls.slurm` |
| denník všetkých experimentov | `docs/EXPERIMENTS.md`, `docs/experiments/lus_segmentation/LUS-0xx.txt` |

**Váhy a vizualizácie:** Synology `synology.cit.fei.tuke.sk` (File Station), priečinok `/datasets/APVV_Lung/DmytroSholtys_JEPA2_1/`.

| Priečinok | Obsah |
|---|---|
| `weights/lus_segmentacia_LUS-022/fold0` … `fold4` | `best.pt` (dekóder + enkóder s LoRA), `metrics.json` |
| `weights/lus_klasifikacia_LUS-024/fold0` … `fold4` | `best.pt` (attentive probe), `metrics.json`, `preds.json` (pravdepodobnosti pre každú val a test snímku) |
| `weights/brats_segmentacia_BRT-001` | váhy pre MRI mozgu (BraTS, FLAIR) |
| `vizualizacia/vis_lus022_131632.zip` | predikcie segmentácie na 18 celých testovacích videách |
| `vizualizacia/vis_brt001_140565.zip` | predikcie na 16 testovacích MRI skenoch |

Pôvodné váhy enkódera V-JEPA 2.1 ViT-B (`vjepa2_1_vitb_dist_vitG_384.pt`) sú od Meta:
https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitb_dist_vitG_384.pt

## 6. Rýchly test

```bash
git clone https://github.com/SDmYtRoH/jepa.git && cd jepa/vjepa21
git clone https://github.com/facebookresearch/vjepa2.git third_party/vjepa2
pip install -r requirements.txt
wget -P weights https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitb_dist_vitG_384.pt
# data: revision_8.zip rozbalený do <DATA>, potom doplnenie anotácií (vznikne frames_label_v2.csv):
python scripts/recover_cvat_tracks.py --root <DATA>
python -m vjepa_seg.evaluate_lus --data_root <DATA> --csv <DATA>/frames_label_v2.csv \
    --vjepa_repo third_party/vjepa2 --encoder_ckpt weights/vjepa2_1_vitb_dist_vitG_384.pt \
    --split_json splits/patient_v2_cv5_fold0.json \
    --seg_ckpt <SYNOLOGY>/weights/lus_segmentacia_LUS-022/fold0/best.pt \
    --cls_ckpt <SYNOLOGY>/weights/lus_klasifikacia_LUS-024/fold0/best.pt --limit 32
```

- Skript vypíše Dice po triedach, accuracy / senzitivitu / špecificitu po triedach a maticu lung sliding pre oba modely.
- `--limit 32` = iba 32 testovacích snímok (na CPU / Apple MPS asi 2 minúty). Bez `--limit` sa vyhodnotí celý testovací fold (na GPU).
- Váhy `fold<k>` treba používať so súborom `patient_v2_cv5_fold<k>.json`. Iba na jeho testovacích videách model netrénoval.

## 7. Ako pozrieť vizualizáciu `vis_lus022_131632`

1. Rozbaliť `vis_lus022_131632.zip`.
2. Otvoriť `vis_lus022_131632/viewer/index.html` v prehliadači (Chrome, Safari, Firefox). Nič netreba inštalovať.
3. Vľavo vybrať video `v00` … `v17`. Videá pre lung sliding:
   - `v14`, `v15`: present;
   - `v13`: absent;
   - `v12`: present, absent aj lung point (oba pásy na jednej snímke).
4. Panely:
   - **Ground truth** = anotácia lekára;
   - **Prediction** = model;
   - **Comparison**: zelená = správne, červená = navyše (FP), modrá = chýba (FN).
5. Ovládanie:
   - Tlačidlá **Annotated frames / All frames**: anotácia je iba na každej ~10. snímke, predikcia je na všetkých.
   - Klávesy `←` `→` = posun o snímku; `[` `]` = skok na ďalšiu anotovanú snímku.
   - Kliknutie na názov triedy zobrazí iba túto triedu.
6. Rovnaké predikcie sú aj ako videá v `mp4/`.

Predikcie sú *out-of-fold*: každé video hodnotil model, ktorý ho pri trénovaní nevidel.
