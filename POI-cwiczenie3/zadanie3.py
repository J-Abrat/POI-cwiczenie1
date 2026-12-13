import os
import numpy as np
import pandas as pd
from PIL import Image
from skimage.feature import graycomatrix, graycoprops
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score


# 1. Wycinanie próbek tekstury z obrazów i zapis do osobnych folderów
def wytnij_probki(kategorie, folder_wyjsciowy="probki", rozmiar=128):
    for kat in kategorie:
        folder_docelowy = os.path.join(folder_wyjsciowy, kat)
        os.makedirs(folder_docelowy, exist_ok=True)
        nr = 0

        for plik in os.listdir(kat):
            if plik.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                sciezka = os.path.join(kat, plik)
                img = Image.open(sciezka)
                szer, wys = img.size

                for y in range(0, wys - rozmiar + 1, rozmiar):
                    for x in range(0, szer - rozmiar + 1, rozmiar):
                        wycinek = img.crop((x, y, x + rozmiar, y + rozmiar))
                        wycinek.save(os.path.join(folder_docelowy, f"probka_{nr}.png"))
                        nr += 1

        print(f"Kategoria '{kat}': zapisano {nr} próbek.")


# 2. Wyznaczanie cech GLCM i zapis do pliku CSV
def wyznacz_cechy(kategorie, folder_probek="probki", plik_csv="cechy_tekstur.csv"):
    cechy_nazwy = ["dissimilarity", "correlation", "contrast", "energy", "homogeneity", "ASM"]
    odleglosci = [1, 3, 5]
    kierunki = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]

    wszystkie_wiersze = []

    for kat in kategorie:
        folder_kat = os.path.join(folder_probek, kat)

        for plik in os.listdir(folder_kat):
            sciezka = os.path.join(folder_kat, plik)

            # Skala szarości i redukcja do 64 poziomów jasności
            img = Image.open(sciezka).convert("L")
            img_64 = (np.array(img) // 4).astype(np.uint8)

            glcm = graycomatrix(
                img_64,
                distances=odleglosci,
                angles=kierunki,
                levels=64,
                symmetric=True,
                normed=True
            )

            wiersz = []
            for nazwa in cechy_nazwy:
                wartosci = graycoprops(glcm, nazwa).flatten()
                wiersz.extend(wartosci)

            wiersz.append(kat)
            wszystkie_wiersze.append(wiersz)

    liczba_cech = len(wszystkie_wiersze[0]) - 1
    kolumny = [f"cecha_{i + 1}" for i in range(liczba_cech)] + ["kategoria"]

    df = pd.DataFrame(wszystkie_wiersze, columns=kolumny)
    df.to_csv(plik_csv, index=False)
    print(f"\nZapisano {len(df)} wektorów cech do pliku '{plik_csv}'.")


# 3. Uczenie i testowanie klasyfikatora SVM
def klasyfikuj(plik_csv="cechy_tekstur.csv"):
    df = pd.read_csv(plik_csv)

    X = df.drop("kategoria", axis=1)
    y = df["kategoria"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    model = SVC(kernel="rbf")
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    dokladnosc = accuracy_score(y_test, y_pred)

    print(f"Dokładność klasyfikatora SVM: {dokladnosc * 100:.2f}%")


# --- GŁÓWNY PROGRAM ---
kategorie = ["Gres", "Laminat", "Tynk"]

wytnij_probki(kategorie, folder_wyjsciowy="probki", rozmiar=128)
wyznacz_cechy(kategorie, folder_probek="probki", plik_csv="cechy_tekstur.csv")
klasyfikuj(plik_csv="cechy_tekstur.csv")