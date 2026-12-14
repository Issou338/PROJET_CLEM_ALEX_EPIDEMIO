import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.impute import KNNImputer
from sklearn.preprocessing import LabelEncoder, StandardScaler
from imblearn.over_sampling import SMOTE

# PARTIE 1 : DETECTION RAPIDE DEES ERREURS ET AFFICHAGE DES DONNEES

# precise_float=True : c'est une IA (Claude) qui nous a fait remarquer que, sans cette option,
# pandas lit certaines valeurs du JSON avec une erreur d'arrondi (0.6 devient 0.6000000000000001).
# Résultat : 11 patients présents dans les 2 hôpitaux n'étaient pas détectés comme doublons
# (23 doublons trouvés au lieu de 34). C'est aussi l'IA qui nous a proposé cette solution.
df_h1 = pd.read_json('liver.json', precise_float=True)
df_h2 = pd.read_csv('liver.csv')

df_combined = pd.concat([df_h1, df_h2])
print(df_combined.head())

print(df_h1.head(3))
print(df_h2.head(3))

df_h1.info()
df_h2.info()

print(df_h1.describe())
print(df_h2.describe())

print(df_h1.isna().sum())
print(df_h2.isna().sum())

df_h2.hist(bins=50, figsize=(20, 15))
plt.show()

#VERIFICATION DU FORMAT DES PROTS
def check_protein_format(prot_str):
    return isinstance(prot_str, str) and prot_str.endswith('mg/dL')

print(df_h2['Total_Proteins'].apply(check_protein_format).value_counts())

print(df_h2[df_h2['Total_Proteins'].apply(check_protein_format) == False]['Total_Proteins'])

def check_protein_missing(prot_str):
    return prot_str.startswith('nan')

print(df_h2['Total_Proteins'].apply(check_protein_missing).value_counts())

#Harm