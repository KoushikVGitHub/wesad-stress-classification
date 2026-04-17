import argparse
import os
import pickle
import numpy as np
import pandas as pd
import scipy.signal as scisig
import scipy.stats
import cvxEDA

MAIN_WESAD_PATH = os.environ.get("WESAD_PATH", "")
savePath = 'data'
subject_feature_path = '/subject_feats'

# E4 (wrist) Sampling Frequencies & Dictionaries
fs_dict = {'ACC': 32, 'BVP': 64, 'EDA': 4, 'TEMP': 4, 'label': 700, 'Resp': 700}
WINDOW_IN_SECONDS = 30
label_dict = {'baseline': 1, 'stress': 2, 'amusement': 0}
int_to_label = {1: 'baseline', 2: 'stress', 0: 'amusement'}
feat_names = None

if not os.path.exists(savePath):
    os.makedirs(savePath)
if not os.path.exists(savePath + subject_feature_path):
    os.makedirs(savePath + subject_feature_path)

def eda_stats(y):
    Fs = fs_dict['EDA']
    if len(y) > 0:
        yn = (y - y.mean()) / y.std()
        [r, p, t, l, d, e, obj] = cvxEDA.cvxEDA(yn, 1. / Fs)
        return [r, p, t, l, d, e, obj]
    else:
        # Return empty lists or default values if y is empty
        return [[] for _ in range(7)]

class SubjectData:
    def __init__(self, main_path, subject_number):
        self.name = f'S{subject_number}'
        with open(os.path.join(main_path, self.name, f'{self.name}.pkl'), 'rb') as file:
            self.data = pickle.load(file, encoding='latin1')
        self.labels = self.data['label']

    def get_wrist_data(self):
        data = self.data['signal']['wrist']
        data['Resp'] = self.data['signal']['chest']['Resp']
        return data

# --- Helper and Feature Functions (mostly unchanged) ---
def butter_lowpass(cutoff, fs, order=5):
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    b, a = scisig.butter(order, normal_cutoff, btype='low', analog=False)
    return b, a

def butter_lowpass_filter(data, cutoff, fs, order=5):
    b, a = butter_lowpass(cutoff, fs, order=order)
    y = scisig.lfilter(b, a, data)
    return y

def get_slope(series):
    if len(series) < 2: return 0
    linreg = scipy.stats.linregress(np.arange(len(series)), series)
    return linreg[0]

def get_window_stats(data, label=-1):
    mean_features = np.mean(data, axis=0)
    std_features = np.std(data, axis=0)
    min_features = np.amin(data, axis=0)
    max_features = np.amax(data, axis=0)
    features = {'mean': mean_features, 'std': std_features, 'min': min_features, 'max': max_features, 'label': label}
    return features

def get_net_accel(data):
    return np.sqrt(data['ACC_x']**2 + data['ACC_y']**2 + data['ACC_z']**2)

def get_peak_freq(x):
    if len(x) < 2: return 0
    f, Pxx = scisig.periodogram(x, fs=fs_dict['BVP']) # Use correct BVP frequency
    psd_dict = {amp: freq for amp, freq in zip(Pxx, f)}
    if not psd_dict: return 0
    return psd_dict[max(psd_dict.keys())]

def filterSignalFIR(data, cutoff=0.4, numtaps=64):
    f = cutoff / (fs_dict['ACC'] / 2.0)
    FIR_coeff = scisig.firwin(numtaps, f)
    return scisig.lfilter(FIR_coeff, 1, data)

# --- Corrected Core Functions ---
def compute_features(e4_data_dict, labels, norm_type=None):
    eda_df = pd.DataFrame(e4_data_dict['EDA'], columns=['EDA'])
    bvp_df = pd.DataFrame(e4_data_dict['BVP'], columns=['BVP'])
    acc_df = pd.DataFrame(e4_data_dict['ACC'], columns=['ACC_x', 'ACC_y', 'ACC_z'])
    temp_df = pd.DataFrame(e4_data_dict['TEMP'], columns=['TEMP'])
    label_df = pd.DataFrame(labels, columns=['label'])
    resp_df = pd.DataFrame(e4_data_dict['Resp'], columns=['Resp'])

    eda_df['EDA'] = butter_lowpass_filter(eda_df['EDA'], 1.0, fs_dict['EDA'], 6)

    # FIX: Correctly filter each accelerometer column individually.
    for col in acc_df.columns:
        acc_df[col] = filterSignalFIR(acc_df[col].values)

    eda_df.index = pd.to_datetime([(1 / fs_dict['EDA']) * i for i in range(len(eda_df))], unit='s')
    bvp_df.index = pd.to_datetime([(1 / fs_dict['BVP']) * i for i in range(len(bvp_df))], unit='s')
    acc_df.index = pd.to_datetime([(1 / fs_dict['ACC']) * i for i in range(len(acc_df))], unit='s')
    temp_df.index = pd.to_datetime([(1 / fs_dict['TEMP']) * i for i in range(len(temp_df))], unit='s')
    label_df.index = pd.to_datetime([(1 / fs_dict['label']) * i for i in range(len(label_df))], unit='s')
    resp_df.index = pd.to_datetime([(1 / fs_dict['Resp']) * i for i in range(len(resp_df))], unit='s')

    r, p, t, l, d, e, obj = eda_stats(eda_df['EDA'])
    eda_df['EDA_phasic'], eda_df['EDA_smna'], eda_df['EDA_tonic'] = r, p, t

    df = eda_df.join(bvp_df, how='outer').join(temp_df, how='outer').join(acc_df, how='outer').join(resp_df, how='outer').join(label_df, how='outer')
    df = df.bfill().ffill().reset_index(drop=True)

    if norm_type == 'std':
        df.iloc[:, :-1] = (df.iloc[:, :-1] - df.iloc[:, :-1].mean()) / df.iloc[:, :-1].std()
    elif norm_type == 'minmax':
        df.iloc[:, :-1] = (df.iloc[:, :-1] - df.iloc[:, :-1].min()) / (df.iloc[:, :-1].max() - df.iloc[:, :-1].min())

    grouped = df.groupby('label')
    baseline = grouped.get_group(1)
    stress = grouped.get_group(2)
    # FIX: Correct label for amusement is 0, not 3.
    amusement = grouped.get_group(0)
    return baseline, stress, amusement

def get_samples(data, n_windows, label):
    global feat_names
    samples = []
    window_len = fs_dict['label'] * WINDOW_IN_SECONDS

    for i in range(n_windows):
        # FIX: Use .iloc for positional slicing and ensure it's a copy.
        w = data.iloc[window_len * i: window_len * (i + 1)].copy()
        if w.empty: continue

        # FIX: Correctly add 'net_acc' as a new column.
        w.loc[:, 'net_acc'] = get_net_accel(w)
        
        wstats = get_window_stats(data=w, label=label)
        
        x = pd.DataFrame(wstats).drop('label', axis=0)
        y = x['label'].iloc[0]
        x.drop('label', axis=1, inplace=True)
        
        if feat_names is None:
            feat_names = ['_'.join([str(row), str(col)]) for row in x.index for col in x.columns]
        
        wdf = pd.DataFrame(x.values.flatten()).T
        wdf.columns = feat_names
        wdf['label'] = y
        
        wdf['BVP_peak_freq'] = get_peak_freq(w['BVP'].dropna())
        wdf['TEMP_slope'] = get_slope(w['TEMP'].dropna())
        samples.append(wdf)

    if not samples: return pd.DataFrame()
    return pd.concat(samples)

def make_patient_data(subject_id):
    subject = SubjectData(main_path=MAIN_WESAD_PATH, subject_number=subject_id)
    e4_data_dict = subject.get_wrist_data()
    baseline, stress, amusement = compute_features(e4_data_dict, subject.labels, norm_type=None)

    n_baseline_wdws = len(baseline) // (fs_dict['label'] * WINDOW_IN_SECONDS)
    n_stress_wdws = len(stress) // (fs_dict['label'] * WINDOW_IN_SECONDS)
    n_amusement_wdws = len(amusement) // (fs_dict['label'] * WINDOW_IN_SECONDS)
    
    print(f'Available windows for S{subject_id}: Baseline: {n_baseline_wdws}, Stress: {n_stress_wdws}, Amusement: {n_amusement_wdws}')
    
    baseline_samples = get_samples(baseline, n_baseline_wdws, 1)
    # NOTE: Downsampling to balance classes.
    if not baseline_samples.empty:
        baseline_samples = baseline_samples.iloc[::2, :]
    
    stress_samples = get_samples(stress, n_stress_wdws, 2)
    amusement_samples = get_samples(amusement, n_amusement_wdws, 0)

    all_samples = pd.concat([baseline_samples, stress_samples, amusement_samples])
    
    # FIX: Remove the line that was dropping the 'label' column and creating one-hot dummies.
    # This ensures the output CSV has a single 'label' column as expected by combine_files().
    
    all_samples.to_csv(f'{savePath}{subject_feature_path}/S{subject_id}_feats_4.csv', index=False)
    subject = None

def combine_files(subjects):
    df_list = []
    for s in subjects:
        try:
            df = pd.read_csv(f'{savePath}{subject_feature_path}/S{s}_feats_4.csv')
            df['subject'] = s
            df_list.append(df)
        except FileNotFoundError:
            print(f"Warning: Feature file for subject S{s} not found. Skipping.")

    if not df_list:
        print("Error: No feature files were found to combine.")
        return

    df = pd.concat(df_list)
    df.reset_index(drop=True, inplace=True)
    df.to_csv(f'{savePath}/may14_feats4.csv', index=False)
    
    counts = df['label'].value_counts()
    print('\nNumber of samples per class in the final combined file:')
    for label, number in zip(counts.index, counts.values):
        print(f'{int_to_label[int(label)]}: {number}')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="Extract windowed features from the WESAD dataset."
    )
    parser.add_argument(
        "--wesad-path",
        default=MAIN_WESAD_PATH,
        help="Path to the WESAD folder containing S2, S3, ... subject subfolders. "
             "Defaults to the WESAD_PATH environment variable.",
    )
    parser.add_argument(
        "--out",
        default=savePath,
        help="Output directory for per-subject and combined feature CSVs.",
    )
    args = parser.parse_args()

    if not args.wesad_path:
        raise SystemExit(
            "Provide --wesad-path or set the WESAD_PATH environment variable."
        )
    MAIN_WESAD_PATH = args.wesad_path
    savePath = args.out
    if not os.path.exists(savePath):
        os.makedirs(savePath)
    if not os.path.exists(savePath + subject_feature_path):
        os.makedirs(savePath + subject_feature_path)

    subject_ids = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17]

    for patient in subject_ids:
        print(f'Processing data for S{patient}...')
        make_patient_data(patient)

    combine_files(subject_ids)
    print('\nProcessing complete.')