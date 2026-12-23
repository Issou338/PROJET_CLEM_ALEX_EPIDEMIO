import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.impute import KNNImputer
from sklearn.preprocessing import StandardScaler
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
def check_bilirubin_consistency(df):
    return df['Direct_Bilirubin'] <= df['Total_Bilirubin']
print(check_bilirubin_consistency(df_combined).value_counts())

def check_ag_consistency(df):
    calculated_ag = df['Albumin'] / (df['Total_Proteins'] - df['Albumin'])
    # tolérance de 0.1 car les ratios sont arrondis au dixieme
    return (calculated_ag - df['Albumin_and_Globulin_Ratio']).abs() <= 0.1

print(check_ag_consistency(df_combined).value_counts())
#on retire les patients ayant une bili directe plu sgrande que la totale car c 'est impossible
#on fait attention à garder les NaN car lorqu'on compare avec un NaN ca donne false
bilirubin_ok = check_bilirubin_consistency(df_combined) | df_combined['Total_Bilirubin'].isna() | df_combined['Direct_Bilirubin'].isna()
df_combined = df_combined[bilirubin_ok]
print(df_combined.shape)

#encodage des données
df_combined = pd.get_dummies(df_combined, columns=['Gender'], dtype=int)

df_combined['Age'] = df_combined['Age'].map({'<20 yo': 0, '21 to 40 yo': 1, '41 to 60 yo': 2,
                                             '61 to 80 yo': 3, '>80 yo': 4})

df_combined['Outcome'] = df_combined['Outcome'].replace(2, 0)
print(df_combined.head())

#Completion des valeurs manquantes
na_columns = df_combined.columns[df_combined.isna().any()].tolist()
print(na_columns)
sns.heatmap(df_combined.isna(), cbar=False)
plt.show()

def data_imputation(df):
    int_columns = df.select_dtypes(include='int').columns.tolist()
    imputer = KNNImputer(n_neighbors=5)
    df_imputed = pd.DataFrame(imputer.fit_transform(df), columns=df.columns)
    df_imputed[int_columns] = df_imputed[int_columns].round(0).astype(int)
    return df_imputed

df_imputed = data_imputation(df_combined)
print(df_imputed.isna().sum())

#detection valeurs aberrantes
def detect_outliers(df, num_std=2, threshold=1):
    outliers = pd.DataFrame(index=df.index)
    for col in df.select_dtypes(include=['number']).columns:
        mean = df[col].mean()
        std_dev = df[col].std()
        lower_bound = mean - num_std * std_dev
        upper_bound = mean + num_std * std_dev
        outliers[col] = (df[col] < lower_bound) | (df[col] > upper_bound)

    outliers['outlier_count'] = outliers.sum(axis=1)
    df['is_outlier'] = outliers['outlier_count'] >= threshold
    return df

def remove_outliers(df, threshold, num_std):
    df_outliers = detect_outliers(df, num_std=num_std, threshold=threshold)
    return df[df_outliers['is_outlier'] == False].drop(columns='is_outlier')

# un patient est retiré si il est à + de 3 écarts-types sur au moins 3 colonnes
df_outliers = remove_outliers(df_imputed.copy(), threshold=3, num_std=3)
print(df_imputed.shape, df_outliers.shape)

#biais de representation: repartitiond es malades selon le sexe et lage 
print(df_outliers['Gender_Male'].value_counts())   # 1 = homme, 0 = femme
print(df_outliers['Age'].value_counts())

df_pos = df_outliers[df_outliers['Outcome'] == 1][['Gender_Male', 'Age']].value_counts()
print(df_pos)

print(pd.crosstab(df_outliers['Gender_Male'], df_outliers['Outcome']))

#equilibre de classe

print(df_outliers['Outcome'].value_counts())

def smote(df):
    X = df.drop('Outcome', axis=1)
    y = df['Outcome']
    smote = SMOTE(random_state=42)
    X_smote, y_smote = smote.fit_resample(X, y)
    df_smote = pd.concat([X_smote, y_smote], axis=1)
    # smote crée des valeurs entre deux patients, donc on arrondit l'âge et le genre
    df_smote[['Age', 'Gender_Male']] = df_smote[['Age', 'Gender_Male']].round(0).astype(int)
    # avec le OneHot, smote peut créer des patients ni homme ni femme (0 dans les 2 colonnes),
    # donc on recalcule Gender_Female à partir de Gender_Male
    df_smote['Gender_Female'] = 1 - df_smote['Gender_Male']
    return df_smote

df_smote = smote(df_outliers)
print(df_smote['Outcome'].value_counts())

#Comparaison des stats avant et apres
def compare_stats(df1, df2):
    stats_df1 = df1.describe().transpose()
    stats_df2 = df2.describe().transpose()
    stats_diff = pd.DataFrame(index=stats_df1.index)

    combined_mean = (stats_df1['mean'] + stats_df2['mean']) / 2
    stats_diff['mean_relative_distance'] = (stats_df1['mean'] - combined_mean) / combined_mean

    combined_std = (stats_df1['std'] + stats_df2['std']) / 2
    stats_diff['std_relative_distance'] = (stats_df1['std'] - combined_std) / combined_std
    return stats_diff

print(compare_stats(df_combined, df_imputed))
print(compare_stats(df_outliers, df_smote))
# plus d'écart ici mais c'est normal car on a ajouté des patients sains qui ont des valeurs plus basses

#Matrice de correlation
plt.figure(figsize=(10, 8))
sns.heatmap(df_smote.corr(), annot=True, fmt='.2f', cmap='coolwarm')
plt.title('Matrice de Corrélation')
plt.show()

#normalisation des données
def standardisation(df):
    scaler = StandardScaler()
    outcome = df['Outcome']
    features = df.drop(columns=['Outcome'])
    features_normalized = pd.DataFrame(scaler.fit_transform(features), columns=features.columns)
    df_standardized = pd.concat([features_normalized, outcome.reset_index(drop=True)], axis=1)
    return df_standardized

df_standardized = standardisation(df_smote)
print(df_standardized.head())

#sauvegarde du fichier nettoyé
df_standardized.to_csv('liver_clean.csv', index=False)
print('Fichier liver_clean.csv enregistré')