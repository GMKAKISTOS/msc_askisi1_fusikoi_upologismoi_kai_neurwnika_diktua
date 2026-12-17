# Ταξινόμηση εικόνων CIFAR-10: από το MLP στα προεκπαιδευμένα μοντέλα

Εργαστηριακή άσκηση 1 του μεταπτυχιακού μαθήματος **Φυσικοί Υπολογισμοί και Νευρωνικά Δίκτυα**.

Συγκρίνονται τρεις προσεγγίσεις ταξινόμησης εικόνων στα ίδια δεδομένα: ένα πλήρως συνδεδεμένο δίκτυο (MLP), ένα μικρό CNN εκπαιδευμένο από την αρχή και μεταφορά μάθησης με MobileNetV2.

[Άνοιγμα στο Google Colab](https://colab.research.google.com/drive/1kvt49tvif1hfBzGPNyBJTpPcSwkLpSuR?usp=sharing)

## Περιεχόμενα

| Αρχείο | Περιγραφή |
|---|---|
| `askisi1_teliko/AM_MLP_CNN_Pretrained.ipynb` | Κώδικας, αποτελέσματα, γραφήματα και σχολιασμός |
| `askisi1_teliko/ASK1-ANNs.pdf` | Εκφώνηση της άσκησης |
| `askisi1_teliko/link.txt` | Σύνδεσμος προς το Colab |

## Δεδομένα

Χρησιμοποιούνται ισορροπημένα υποσύνολα του CIFAR-10 (εικόνες 32×32×3, 10 κλάσεις) με `seed=42`.

| Υποσύνολο | Ανά κλάση | Σύνολο |
|---|---|---|
| Training | 1.000 | 10.000 |
| Validation | 200 | 2.000 |
| Test | 200 | 2.000 |

## Μοντέλα

- **Baseline:** προβλέπει πάντα την κλάση 0.
- **MLP:** Flatten → Dense(128, ReLU) → Dense(10, Softmax).
- **CNN:** Conv2D(32) → MaxPooling → Conv2D(64) → MaxPooling → GlobalAveragePooling → Dense(64) → Dense(10).
- **MobileNetV2:** `alpha=0.35`, βάρη ImageNet, παγωμένη βάση, είσοδος 96×96 και νέα κεφαλή Dense(10).

Η εκπαίδευση γίνεται με Adam (learning rate 0,001), batch size 64 έως 10 epochs και EarlyStopping (patience 3).

## Αποτελέσματα

| Μοντέλο | Val Accuracy | Val Macro-F1 | Test Accuracy | Test Macro-F1 | Παράμετροι |
|---|---|---|---|---|---|
| Baseline | 10,00% | 0,018 | 10,00% | 0,018 | 0 |
| MLP | 38,85% | 0,377 | 38,30% | 0,371 | 394.634 |
| CNN | 39,20% | 0,379 | 39,50% | 0,379 | 24.202 |
| **MobileNetV2** | **82,35%** | **0,823** | **80,85%** | **0,807** | 423.018 (12.810 εκπαιδεύσιμες) |

Το MobileNetV2 επιλέχθηκε με βάση το validation macro-F1 πριν από την αξιολόγηση στο test. Το CNN πέτυχε επίδοση παρόμοια με το MLP με περίπου 16 φορές λιγότερες παραμέτρους.

### Χρόνοι εκτέλεσης (CPU)

| Εργασία | Χρόνος |
|---|---|
| Εκπαίδευση MLP | 47 s |
| Εκπαίδευση CNN | 190 s |
| Εξαγωγή χαρακτηριστικών MobileNetV2 (train + validation) | 148 s |
| Εκπαίδευση κεφαλής MobileNetV2 | 27 s |

## Εκτέλεση

**Google Colab:** ανοίξτε τον σύνδεσμο και επιλέξτε GPU (αν υπάρχει) από *Runtime → Change runtime type* και πατήστε *Runtime → Run all*.

**Τοπικά:**

```bash
git clone https://github.com/GMKAKISTOS/msc_askisi1_fusikoi_upologismoi_kai_neurwnika_diktua.git
cd msc_askisi1_fusikoi_upologismoi_kai_neurwnika_diktua
pip install tensorflow numpy matplotlib scikit-learn jupyter
jupyter notebook askisi1_teliko/AM_MLP_CNN_Pretrained.ipynb
```

Στην πρώτη εκτέλεση χρειάζεται σύνδεση στο διαδίκτυο για τη λήψη του CIFAR-10 και των βαρών ImageNet.

Τα αποθηκευμένα αποτελέσματα προέκυψαν με Python 3.14.0, TensorFlow 2.22.0, Keras 3.16.0, NumPy 2.5.5 και scikit-learn 1.10.0. Μικρές αποκλίσεις σε άλλο περιβάλλον είναι αναμενόμενες.

## Περιορισμοί

- Χρησιμοποιείται μόνο υποσύνολο του CIFAR-10 με μία εκτέλεση ανά μοντέλο.
- Δεν εφαρμόζεται data augmentation ή fine-tuning.
- Η σύγκριση δεν απομονώνει την επίδραση της προεκπαίδευσης αφού διαφέρουν επίσης η αρχιτεκτονική και η ανάλυση εισόδου.

## Συγγραφέας

Παναγιώτης Χρονόπουλος
