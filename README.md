# Cross-Species BCI: Geometrie Riemanniana pentru Alinierea Conectivitatii Functionale Trans-Specie (Om - Caine)

Acest repository contine implementarea experimentala si documentatia aferenta proiectului de cercetare privind **fezabilitatea si limitele transferului de invatare trans-specie (Om -> Caine)** in Interfetele Creier-Computer (BCI) si neuroimagistica computationala, utilizand **Geometria Riemanniana** pe varietatea matricilor simetrice pozitiv definite ($\mathcal{S}_{++}^4$), **centrarea Riemanniana Frechet in Matricea Identitate ($I_4$)** si **rotatia ortogonala Procrustes** in spatiul tangent $\mathbb{R}^{10}$.

---

## 1. Obiectivul Cercetarii

Proiectul evalueaza fezabilitatea alinierii geometrice a conectivitatii functionale din circuitul fronto-striatal (**Nucleul Caudat** si **Nucleus Accumbens**, stang/drept) intre om si caine in timpul procesarii stimulilor emotionali pozitivi. Prin estimarea matricilor de covarianta regularizate analitic Ledoit-Wolf pe varietatea SPD $4 \times 4$, centrarea mediilor Riemanniene Frechet in Matricea Identitate ($I_4$) si aplicarea rotatiei Procrustes in spatiul tangent, urmarim cuantificarea separata a convergentei geodezice globale ($CI$) si a performantei de clasificare Zero-Shot transductive vs. Few-Shot inductive fara scurgere de date (*data leakage*).

### Ipoteze de Lucru
- **H1 (Convergenta Geometrica Globala pe Varietatea SPD):** Dupa centrarea mediilor Riemanniene Frechet ale fiecarui domeniu in Matricea Identitate ($I_4$), distanta geodezica medie calculata pe perechi indexate de epoci inter-specie scade fata de starea nealiniata ($CI > 0$), reflectand eliminarea deplasarii globale de ordinul al doilea.
- **H2 (Fezabilitate si Limite Anatomice ale Transferului):** Transportul paralel in Matricea Identitate ($I_4$) combinat cu rotatia ortogonala Procrustes in spatiul tangent recupereaza separabilitatea claselor pe un test sintetic de consistenta algebrica (*sanity check*), insa pe date fMRI reale brute transferul ramane limitat in absenta coregistrarii anatomice stereotaxice la nivelul speciei tinta.

---

## 2. Rezultate Principale (Sintetic vs. fMRI Real)

| Metrica Evaluata | Set Sintetic (Sanity Check) | Date Reale fMRI (OpenNeuro + Zenodo) |
| :--- | :---: | :---: |
| **Epoci (Om / Caine)** | 80 / 60 | 40 (pilot $N=2/16$) / 320 ($N=8$) |
| **Dist. Geodezica Raw ($d_{\text{before}}$)** | 1.4015 ($\pm 0.32$) | 1.3648 ($\pm 0.69$) |
| **Dist. Geodezica Aliniat ($d_{\text{after}}$)** | 0.9673 ($\pm 0.30$) | 1.2132 ($\pm 0.61$) |
| **Indice Convergenta ($CI$)** | **0.3099** (30.99%) | **0.1111** (11.11%) |
| **Test Permutare Clasa ($p_{\text{perm}}$)** | 0.4628 (n.s.) | 0.8856 (n.s.) |
| **Zero-Shot MDM Raw** | 100.0% [94.0%, 100.0%] | 47.8% [42.4%, 53.3%] |
| **Zero-Shot LDA Unaligned** | 100.0% [94.0%, 100.0%] | 48.1% [42.7%, 53.6%] |
| **Zero-Shot Riemann (transductiv)** | **100.0%** [94.0%, 100.0%] | **48.4%** [43.0%, 53.9%] |
| **Few-Shot (15% calib, inductiv)** | **100.0%** ($\pm 0.0\%$) | **47.9%** ($\pm 1.9\%$) |

- **Seturi de date reale utilizate:** OpenNeuro `ds003548` (lot pilot uman $N=2$ subiecti din 16, $\text{TR}=2.0\text{ s}$, spatiu MNI152, atlas Harvard-Oxford Subcortical) si Zenodo `10.5281/zenodo.18475405` (`Exp01_raw`, $N=8$ caini treji, $\text{TR}=1.75\text{ s}$, spatiu nativ, masti sferice de raza 3 voxeli pe coordonate fixe).
- **Concluzie cheie:** Centrarea Riemanniana reduce decalajul geometric global atat pe date sintetice ($CI = 0.3099$), cat si pe date fMRI reale ($CI = 0.1111$), dar transferul discriminativ single-trial esueaza pe volumele canine brute necoregistrate stereotaxic (~48%, la nivelul sansei).

---

## 3. Structura Proiectului

```text
cross-species-bci-riemannian/
├── data/                                    # Date brute fMRI, masti anatomice si matrici SPD
├── docs/                                    # Documentatia cercetarii si raportul final IEEE TBME
│   └── Raport_Cercetare_Final_TBME_v4.docx
├── results/                                 # Metrici JSON si figurile generate pentru raport
│   ├── h1_validation_metrics.json           # Rezultatele numerice, CI 95% si testul de permutare
│   ├── fig1_riemannian_alignment_pca.png    # Proiectia PCA in spatiul tangent (inainte vs. dupa)
│   ├── fig2_connectivity_fingerprints.png   # Matricile medii de conectivitate log-euclidiana 4x4
│   └── fig3_geodesic_metrics_permutation.png # Distantele geodezice d_R si performanta transferului
├── src/                                     # Codul sursa al pipeline-ului experimental
│   ├── 01_preprocessing_roi.py              # Generare set sintetic + extractie ROI fMRI (Nilearn)
│   ├── 02_riemannian_alignment.py           # Estimare SPD Ledoit-Wolf, centrare Frechet & Procrustes
│   ├── 03_validate_h1.py                    # Calcul CI, Zero-Shot transductiv & Few-Shot inductiv
│   └── 04_visualization.py                  # Generarea automata a figurilor din raport
├── .gitignore
├── README.md
└── requirements.txt
