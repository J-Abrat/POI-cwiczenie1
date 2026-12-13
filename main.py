import random
import math

def generuj_poziom(liczba_punktow, x, y, z=0):
    punkty = []
    for i in range(liczba_punktow):
        px = random.uniform(0, x)
        py = random.uniform(0, y)
        punkty.append((px, py, z))
    return punkty

def generuj_pion(liczba_punktow, x, z, y=0):
    punkty = []
    for i in range(liczba_punktow):
        px = random.uniform(0, x)
        pz = random.uniform(0, z)
        punkty.append((px, y, pz))
    return punkty

def generuj_cylinder(liczba_punktow, promien, z):
    punkty = []
    for i in range(liczba_punktow):
        kat = random.uniform(0, 2 * math.pi)
        px = promien * math.cos(kat)
        py = promien * math.sin(kat)
        pz = random.uniform(0, z)
        punkty.append((px, py, pz))
    return punkty

def zapis(punkty, nazwa_pliku):
    with open(nazwa_pliku, 'w') as plik:
        for px, py, pz in punkty:
            plik.write(f"{px} {py} {pz}\n")

# Przykładowe wywoąłnie funkcji:
punkty_poziom = generuj_poziom(5000, 10, 10)
zapis(punkty_poziom, "poziom.xyz")

punkty_pion = generuj_pion(5000, 10, 10)
zapis(punkty_pion, "pion.xyz")

punkty_cylinder = generuj_cylinder(10000, 5, 10)
zapis(punkty_cylinder, "cylinder.xyz")