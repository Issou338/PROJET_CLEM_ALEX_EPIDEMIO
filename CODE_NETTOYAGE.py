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

##correction des erreurs et harmonisation

def extract_protein_value(prot_str):
        value = float(prot_str.split()[0])   # 'nan' donne un vrai NaN
        if check_protein_format(prot_str):
            value = value / 1000             # mg/dL -> g/dL
        return value

df_h2['Total_Proteins'] = df_h2['Total_Proteins'].apply(extract_protein_value)
print(df_h2['Total_Proteins'].describe())
print(df_h2['Total_Proteins'].isna().sum())   # on retrouve bien les 4 valeurs manquantes

def harmonize_bilirubin(df):
    df['Total_Bilirubin'] = df['Total_Bilirubin'] / 10
    df['Direct_Bilirubin'] = df['Direct_Bilirubin'] / 10
    return df

df_h2 = harmonize_bilirubin(df_h2)
print(df_h2.describe())

#renommer les colonnes
df_h2.rename(columns={'ALT': 'Alamine_Aminotransferase',
                      'AST': 'Aspartate_Aminotransferase',
                      'Result': 'Outcome'}, inplace=True)
print(df_h2.head())

#concqténer
df_combined = pd.concat([df_h1, df_h2], ignore_index=True)
print(df_combined.head())
print(df_combined.shape)

#suppr dublons
print(df_combined.duplicated().value_counts())   # nombre de doublons avant suppression
df_combined = df_combined.drop_duplicates()
print(df_combined.head())

#veriication coherence des données : bilirubine directe < B totale
#A/G=Albumine/globuline, et globuline=prot total-albumine
def check_bilirubin(df):
    return df['Direct_Bilirubin'] <= df['Total_Bilirubin']
#test





