#!/usr/bin/env python3
import pandas as pd
import argparse

def prepare_ddi(mapped_tsv, filtered_csv, out_csv):
    # Load mapped interactions (with labels)
    mapped = pd.read_csv(mapped_tsv, sep='\t')
    mapped = mapped.rename(columns={
        'drugbank_id_1':'drugA_id',
        'drugbank_id_2':'drugB_id',
        'chembl_id_1':'chembl_id_1',
        'chembl_id_2':'chembl_id_2',
        'interaction':'interaction',
        'label':'label'
    })
    mapped = mapped[['drugA_id','drugB_id','chembl_id_1','chembl_id_2','interaction','label']]

    # Load filtered interactions (all positive, label=1)
    filtered = pd.read_csv(filtered_csv)
    filtered = filtered.rename(columns={
        'drugbank_id_1':'drugA_id',
        'drugbank_id_2':'drugB_id'
    })
    filtered['label'] = 1
    filtered = filtered[['drugA_id','drugB_id','chembl_id_1','chembl_id_2','interaction','label']]

    # Concatenate and drop duplicates
    combined = pd.concat([mapped, filtered], ignore_index=True)
    combined = combined.drop_duplicates(subset=['drugA_id','drugB_id'])

    # Save
    combined.to_csv(out_csv, index=False)
    print(f"Wrote master DDI set → {out_csv}")
    print(f"  • Total pairs: {len(combined)}")

if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('-m','--mapped',  default='drug_interactions_mapped.tsv', help='Mapped DDI TSV')
    p.add_argument('-f','--filtered',default='ddi_pairs_filtered.csv',  help='Filtered DDI CSV')
    p.add_argument('-o','--out',     default='ddi_master.csv',          help='Output master DDI CSV')
    args = p.parse_args()
    prepare_ddi(args.mapped, args.filtered, args.out)
