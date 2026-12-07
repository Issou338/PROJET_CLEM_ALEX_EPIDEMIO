# PHASE 1 - Comparaison de liver.json et liver.csv pour repérer les erreurs

import pandas as pd
import matplotlib.pyplot as plt

df_h1 = pd.read_json("liver.json")
df_h2 = pd.read_csv("liver.csv")

# 1) Noms des colonnes
print(df_h1.columns)
print(df_h2.columns)
# -> ALT, AST et Result dans le CSV ont un autre nom dans le JSON

# 2) Types des colonnes
df_h1.info()
df_h2.info()
print(df_h2["Total_Proteins"].head())
# -> Total_Proteins est du texte dans le CSV, avec l'unité dedans ("7800.0 mg/dL")

# Comme pour l'insuline dans l'atelier 1 :
# on vérifie que toutes les valeurs sont bien en mg/dL
def check_proteins_format(proteins_str):
    return proteins_str.endswith("mg/dL")

print(df_h2["Total_Proteins"].apply(check_proteins_format).all())
# -> False : certaines valeurs ne sont pas en mg/dL, on regarde lesquelles
print(df_h2[~df_h2["Total_Proteins"].apply(check_proteins_format)]["Total_Proteins"])
# -> 7 valeurs sont en g/dL (ex : "4.6 g/dL") : deux unités dans la même colonne

# On extrait la partie nombre pour voir si tout se convertit bien
valeurs = df_h2["Total_Proteins"].str.split(" ").str[0].astype(float)
print(valeurs.isna().sum())
# -> 4 valeurs manquantes apparaissent alors qu'il n'y en avait aucune avant
print(df_h2[valeurs.isna()]["Total_Proteins"])
# -> ce sont des "nan mg/dL" : des valeurs manquantes écrites en texte,
#    que isna() ne voyait pas

# 3) Statistiques
print(df_h1.describe())
print(df_h2.describe())
df_h1.hist(figsize=(12, 8))
df_h2.hist(figsize=(12, 8))
plt.show()
# -> les bilirubines du CSV sont environ 10 fois plus grandes (mg/L au lieu de mg/dL)

# 4) Valeurs manquantes et doublons
print(df_h1.isna().sum())
print(df_h2.isna().sum())
print(df_h1.duplicated().sum(), df_h2.duplicated().sum())
# -> beaucoup de manquants pour ALT et le ratio A/G, 5 doublons dans le JSON
