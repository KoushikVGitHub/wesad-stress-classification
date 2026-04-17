import argparse
import os
import re
import pandas as pd

DEFAULT_WESAD_DATA_PATH = os.environ.get("WESAD_PATH", "")
DEFAULT_PROCESSED_DATA_PATH = os.environ.get("WESAD_PROCESSED_PATH", "data")

class rparser:
    # Class-level constants
    VALUE_EXTRACT_KEYS = {
        "age": {'search_key': 'Age', 'delimiter': ':'},
        "height": {'search_key': 'Height', 'delimiter': ':'},
        "weight": {'search_key': 'Weight', 'delimiter': ':'},
        "gender": {'search_key': 'Gender', 'delimiter': ':'},
        "dominant_hand": {'search_key': 'Dominant', 'delimiter': ':'},
        "coffee_today": {'search_key': 'Did you drink coffee today', 'delimiter': '? '},
        "coffee_last_hour": {'search_key': 'Did you drink coffee within the last hour', 'delimiter': '? '},
        "sport_today": {'search_key': 'Did you do any sports today', 'delimiter': '? '},
        "smoker": {'search_key': 'Are you a smoker', 'delimiter': '? '},
        "smoke_last_hour": {'search_key': 'Did you smoke within the last hour', 'delimiter': '? '},
        "feel_ill_today": {'search_key': 'Do you feel ill today', 'delimiter': '? '}
    }
    parse_file_suffix = '_readme.txt'

    def __init__(self, raw_data_path, processed_data_path):
        # FIX: Paths are now passed into the class for flexibility
        self.raw_data_path = raw_data_path
        self.processed_path = processed_data_path

        # FIX: Check if the raw data path exists before proceeding
        if not os.path.exists(self.raw_data_path):
            print(f"Error: Raw data path does not exist: {self.raw_data_path}")
            return

        # Discover subject directories
        self.readme_locations = {
            subject_dir: os.path.join(self.raw_data_path, subject_dir)
            for subject_dir in os.listdir(self.raw_data_path)
            if re.match('^S[0-9]{1,2}$', subject_dir)
        }

        # Check if parsed readme file is available
        self.readme_csv_path = os.path.join(self.processed_path, 'readmes.csv')
        if not os.path.isfile(self.readme_csv_path):
            print('Parsing Readme files...')
            self.parse_all_readmes()
        else:
            print('Readme files already parsed.')

        self.merge_with_feature_data()

    def parse_readme(self, subject_id):
        # FIX: Use os.path.join for robust path creation
        readme_path = os.path.join(self.readme_locations[subject_id], subject_id + self.parse_file_suffix)
        with open(readme_path, 'r') as f:
            lines = f.read().split('\n')

        readme_dict = {}
        for item in lines:
            for key, value_info in self.VALUE_EXTRACT_KEYS.items():
                if item.startswith(value_info['search_key']):
                    # FIX: Split only once and strip whitespace from the value
                    try:
                        _, v = item.split(value_info['delimiter'], 1)
                        readme_dict[key] = v.strip()
                    except ValueError:
                        # Handle cases where the delimiter might not be present
                        readme_dict[key] = ''
                    break
        return readme_dict

    def parse_all_readmes(self):
        dframes = [pd.DataFrame(self.parse_readme(sid), index=[sid]) for sid in self.readme_locations]
        df = pd.concat(dframes)
        df.to_csv(self.readme_csv_path)
        print(f"Parsed readme data saved to: {self.readme_csv_path}")

    def merge_with_feature_data(self):
        # FIX: Construct paths using the configured processed_path
        feature_file_path = os.path.join(self.processed_path, 'may14_feats4.csv')
        output_path = os.path.join(self.processed_path, 'm14_merged.csv')

        if not os.path.isfile(feature_file_path):
            print(f'Error: Feature data not found at {feature_file_path}. Please run data_wrangling.py first.')
            return

        feat_df = pd.read_csv(feature_file_path, index_col=0)
        readme_df = pd.read_csv(self.readme_csv_path, index_col=0)

        # FIX: Explicitly define columns to one-hot encode for robustness
        categorical_cols = [
            'gender', 'dominant_hand', 'coffee_today', 'coffee_last_hour',
            'sport_today', 'smoker', 'smoke_last_hour', 'feel_ill_today'
        ]
        # Ensure columns exist before trying to encode them
        cols_to_encode = [col for col in categorical_cols if col in readme_df.columns]
        dummy_df = pd.get_dummies(readme_df, columns=cols_to_encode)
        
        dummy_df['subject'] = dummy_df.index.str[1:].astype(int)
        
        merged_df = pd.merge(feat_df, dummy_df, on='subject', how='left')
        merged_df.to_csv(output_path)
        print(f"Successfully merged data and saved to: {output_path}")

if __name__ == '__main__':
    arg_parser = argparse.ArgumentParser(
        description="Parse WESAD per-subject readme files and merge with extracted features."
    )
    arg_parser.add_argument(
        "--wesad-path",
        default=DEFAULT_WESAD_DATA_PATH,
        help="Path to the WESAD folder containing subject subfolders. "
             "Defaults to the WESAD_PATH environment variable.",
    )
    arg_parser.add_argument(
        "--processed-path",
        default=DEFAULT_PROCESSED_DATA_PATH,
        help="Directory containing the feature CSV (may14_feats4.csv). "
             "Defaults to the WESAD_PROCESSED_PATH env var, or 'data'.",
    )
    args = arg_parser.parse_args()

    if not args.wesad_path:
        raise SystemExit(
            "Provide --wesad-path or set the WESAD_PATH environment variable."
        )

    rparser(raw_data_path=args.wesad_path, processed_data_path=args.processed_path)