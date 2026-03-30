# Run the following in Terminal:\
# python -m uvicorn ML_model_plugin:app --reload \
# then go to\
# http://localhost:8000/docs
import chemaxon as cxn
from rdkit import Chem
from rdkit.ML.Descriptors import MoleculeDescriptors
from descriptors import rdkit_descriptor_names
import pandas as pd
import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel


# Start the script with: uvicorn ML_model_plugin:app
# Go to: http://localhost:8000/docs

app = FastAPI()

# Define request schema
class StructureRequest(BaseModel):
    structure: str

# RDkit descriptor initialization
rdkit_calculator = MoleculeDescriptors.MolecularDescriptorCalculator(rdkit_descriptor_names)

# Load model and feature list
loaded_model = joblib.load('best_model.pkl')
expected_features = joblib.load('filtered_features.pkl')

# Descriptor generator function
def compute_properties(smi):
    
    mol = cxn.import_mol(smi)
    rdkit_mol = Chem.MolFromSmiles(smi)

    #CHEMTERM helper function
    def c(expr):
        return cxn.evaluate(mol, expr)
    
    # CHEMAXON DESCRIPTORS ---------------

    # Generate logD at multiple pH values
    logd_ph_values = [3.4, 5.4, 7.4, 9.4, 11.4]
    logd_dict = {f'LOGD[{pH}]': cxn.logd(mol, pH=pH) for pH in logd_ph_values}

    # Generate atomcounts for chosen atoms
    atomcount_values = [1, 6, 7, 8, 9, 15, 16, 17]
    atomcount_dict = {f'ATOMCOUNT({No})': c(f"atomCount('{No}')") for No in atomcount_values}

    # Generate ECFP fingerprint bit array
    fp = cxn.ecfp(mol, 4, 1024)
    binary_string = ''.join(fp.to_binary_string())
    bit_array = list(map(int, binary_string))

    # RDKIT DESCRIPTORS ---------------
    
    # RDkit descriptor calculation
    rdkit_descriptor_values = rdkit_calculator.CalcDescriptors(rdkit_mol)
    rdkit_dict = dict(zip(rdkit_descriptor_names, rdkit_descriptor_values))
    
    # DESCRIPTOR GENERATION ---------------

    return pd.Series({
        **logd_dict,
        **atomcount_dict,
        **{f'FP_{i}': bit for i, bit in enumerate(bit_array)},
        'LOGP': cxn.logp(mol),
        'PSA': c("psa()"),
        'apKamin': c("min(apKa('1'),14)"),
        'apKamax': c("max(bpKa('1'),0)"),
        'hlb': c("hlb()"),
        'mass': c("mass()"),
        'maxcharge': c("max(charge())"),
        'mincharge': c("min(charge())"),
        'donorCount': c("donorCount()"),
        'donorSiteCount': c("donorSiteCount()"),
        'acceptorCount': c("acceptorCount()"),
        'acceptorSiteCount': c("acceptorSiteCount()"),
        'hmoPiEnergy()': c("hmoPiEnergy()"),
        'mpo': c("mpo()"),
        'logS': c("logS()"),
        'aliphaticAtomCount': c("aliphaticAtomCount"),
        'aliphaticRingCount': c("aliphaticRingCount"),
        'aromaticAtomCount': c("aromaticAtomCount"),
        'aromaticRingCount': c("aromaticRingCount"),
        'atomCount': c("atomCount"),
        'balabanIndex': c("balabanIndex"),
        'bondCount': c("bondCount"),
        'carboRingCount': c("carboRingCount"),
        'chainAtomCount': c("chainAtomCount"),
        'cyclomaticNumber': c("cyclomaticNumber"),
        'fsp3': c("fsp3"),
        'fusedAliphaticRingCount': c("fusedAliphaticRingCount"),
        'fusedAromaticRingCount': c("fusedAromaticRingCount"),
        'fusedRingCount': c("fusedRingCount"),
        'hararyIndex': c("hararyIndex"),
        'heteroaliphaticRingCount': c("heteroaliphaticRingCount"),
        'heteroaromaticRingCount': c("heteroaromaticRingCount"),
        'heteroRingCount': c("heteroRingCount"),
        'hyperWienerIndex': c("hyperWienerIndex"),
        'largestConjugatedSystemSize': c("largestConjugatedSystemSize"),
        'largestRingSize': c("largestRingSize"),
        'largestRingSystemSize': c("largestRingSystemSize"),
        'plattIndex': c("plattIndex"),
        'randicIndex': c("randicIndex"),
        'ringAtomCount': c("ringAtomCount"),
        'ringBondCount': c("ringBondCount"),
        'ringSystemCount': c("ringSystemCount"),
        'rotatableBondCount': c("rotatableBondCount"),
        'smallestRingSize': c("smallestRingSize"),
        'smallestRingSystemSize': c("smallestRingSystemSize"),
        'szegedIndex': c("szegedIndex"),
        'wienerIndex': c("wienerIndex"),
        'wienerPolarity': c("wienerPolarity"),
        **rdkit_dict
    })

### FASTAPI APP ###

@app.get("/")
async def plugin_signature():
    return {
        "type": "realtime",
        "name": "Custom ML model",
        "label": "Custom ML model",
        "domains": ["*"],
        "template": '''<div>{{client.structure}}</div>''',
        "update": "update"
    }

@app.post("/update")
async def calculate(request: StructureRequest):
    try:
        structure = request.structure
        if not structure:
            raise HTTPException(status_code=400, detail="Missing 'structure'")

        # Import molecule and convert to SMILES
        imported_mol = cxn.import_mol(structure)
        smiles = cxn.export_mol(imported_mol, 'smiles')

        # Create a DataFrame for prediction
        df_predict = pd.DataFrame([{'SMILES': smiles}])
        
        # Descriptor generation per SMILES
        df_predict = df_predict['SMILES'].apply(compute_properties)

        # Prepare feature set
        df_features = df_predict[expected_features]
        if df_features.isna().any().any():
            print("Warning: NaN values detected in features")

        # Predict using the loaded model
        y_pred = loaded_model.predict(df_features)
        predicted_activity = float(y_pred[0])

        # Prepare response to DH
        return {
            "client": request.dict(),
            "report": {
                "Predicted activity": predicted_activity
            }
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))