#!/usr/bin/env python3
# parse_drugbank.py

import xml.etree.ElementTree as ET
import csv
import argparse

def parse_drugbank(xml_path, drug_csv, inter_csv):
    # 1) Extract drug metadata
    with open(drug_csv, 'w', newline='', encoding='utf-8') as df:
        w = csv.writer(df)
        w.writerow(['drugbank_id', 'name', 'smiles'])
        # parse XML
        for _, elem in ET.iterparse(xml_path, events=('end',)):
            if elem.tag == 'drug':
                pid    = next((x.text for x in elem.findall('drugbank-id') if x.get('primary')=='true'), '')
                name   = elem.findtext('name','')
                smiles = ''
                for p in elem.findall('calculated-properties/property'):
                    if p.findtext('kind','')=='SMILES':
                        smiles = p.findtext('value','')
                        break
                w.writerow([pid, name, smiles])
                elem.clear()
    print(f"Written drugs       → {drug_csv}")

    # 2) Extract drug–drug interactions
    with open(inter_csv, 'w', newline='', encoding='utf-8') as inf:
        w = csv.writer(inf)
        w.writerow(['drugA_id', 'drugB_id', 'description'])
        for _, elem in ET.iterparse(xml_path, events=('end',)):
            if elem.tag == 'drug':
                src = next((x.text for x in elem.findall('drugbank-id') if x.get('primary')=='true'), '')
                for di in elem.findall('drug-interactions/drug-interaction'):
                    other = di.findtext('drugbank-id','')
                    desc  = di.findtext('description','')
                    if src and other:
                        w.writerow([src, other, desc])
                elem.clear()
    print(f"Written interactions→ {inter_csv}")

if __name__=='__main__':
    p = argparse.ArgumentParser(description="Parse DrugBank XML to CSVs")
    p.add_argument('-x','--xml',   required=True, help='Path to full database.xml')
    p.add_argument('-d','--drugs', default='drugbank_drugs.csv', help='Output CSV for drugs')
    p.add_argument('-i','--ints',  default='drugbank_interactions.csv', help='Output CSV for interactions')
    args = p.parse_args()
    parse_drugbank(args.xml, args.drugs, args.ints)
