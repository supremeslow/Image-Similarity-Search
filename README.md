# Image Similarity Search na CIFAR-10

Semestrálne zadanie č. 4, Technická univerzita v Košiciach, Strojnícka fakulta, 2026/2027

**Autori** Bc. Samuel Džubák a Bc. Peter Hanzély

Program v MATLABe vyhľadá pre každý vstupný obrázok päť najpodobnejších obrázkov z databázy CIFAR-10. Porovnáva príznaky z predtrénovanej siete ResNet-18 s farebnými histogramami RGB.

## Požiadavky

- MATLAB s funkciami `tiledlayout` a `exportgraphics`
- Deep Learning Toolbox
- Deep Learning Toolbox Model for ResNet-18 Network
- Image Processing Toolbox pre funkciu `imresize`
- Internetové pripojenie pri prvom stiahnutí dát

## Spustenie

1. Stiahni repozitár a rozbaľ ho.
2. V MATLABe nastav ako aktuálny priečinok adresár so súborom `zadanie_4_Dzubak_Hanzely.m`.
3. V okne Command Window spusti príkaz

```matlab
zadanie_4_Dzubak_Hanzely
```

Skript pri prvom spustení stiahne [CIFAR-10 vo formáte pre MATLAB](https://www.cs.toronto.edu/~kriz/cifar.html) a rozbalí ho do priečinka `cifar10_data`. Ak už máš dáta stiahnuté, súbory `data_batch_1.mat` až `data_batch_5.mat` a `test_batch.mat` ulož do `cifar10_data/cifar-10-batches-mat/`.

## Postup

Databázu tvorí 10 000 testovacích obrázkov. Z trénovacej časti skript náhodne vyberie 100 obrázkov z každej z 10 tried, spolu 1 000 dotazov. Generátor náhodných čísel nastaví príkazom `rng(42)`.

- **ResNet-18** spracuje obrázky zväčšené na 224 × 224 pixelov. Z vrstvy `pool5` získame 512 hodnôt pre každý obrázok. Váhy siete sa nemenia.
- **Farebný histogram** rozdelí každý kanál RGB na osem úrovní. Výsledných 512 hodnôt vyjadruje podiel pixelov v jednotlivých farebných intervaloch.

Pre oba typy príznakov skript zoradí obrázky podľa kosínusovej podobnosti aj podľa euklidovskej vzdialenosti. Prvých desať výsledkov použije na výpočet metrík a prvých päť zobrazí v galérii. Trieda obrázka slúži pri výbere dotazov a hodnotení, do výpočtu podobnosti nevstupuje.

## Výsledky zo semestrálnej práce

Precision@k vyjadruje priemerný podiel obrázkov rovnakej triedy ako dotaz medzi prvými k výsledkami.

| Príznaky | Metrika | P@1 | P@5 | P@10 |
|---|---|---:|---:|---:|
| ResNet-18 | Kosínusová podobnosť | 0,816 | **0,770** | 0,748 |
| ResNet-18 | Euklidovská vzdialenosť | 0,797 | 0,742 | 0,715 |
| Histogram RGB | Kosínusová podobnosť | 0,244 | 0,220 | 0,214 |
| Histogram RGB | Euklidovská vzdialenosť | 0,253 | 0,230 | 0,223 |

Najlepšiu hodnotu Precision@5 dosiahla sieť ResNet-18 s kosínusovou podobnosťou. V priemere patrilo 77 % z prvých piatich výsledkov do rovnakej triedy ako dotaz.

## Výstupy

Skript vytvorí priečinok `vysledky` a uloží doň tieto súbory.

| Súbor | Obsah |
|---|---|
| `metriky.csv` | Precision@1, Precision@5 a Precision@10 pre všetky štyri kombinácie |
| `p5_podla_tried.csv` | Precision@5 pre každú triedu a kombináciu |
| `p5_podla_tried.png` | Graf porovnania oboch typov príznakov pri kosínusovej podobnosti |
| `galeria_cnn.png`, `galeria_farba.png` | Desať dotazov a päť výsledkov pre každý dotaz. Zelený rám označuje zhodu triedy, červený odlišnú triedu. |
| `matica_cnn.png`, `matica_farba.png` | Matice zámen pre prvých päť výsledkov pri kosínusovej podobnosti |
| `vysledky.mat` | Tabuľky výsledkov a časy extrakcie príznakov |
