#! /bin/bash
cd ImageNetV2_pytorch
pip install .
cd ../CT-CLIP/CT_CLIP
pip install -e .
cd ../transformer_maskgit
pip install .


# training...
python /xintong.wu/Projects/BrainLM/CT-CLIP/scripts/ct_vocabfine_train.py
# validation...
python /xintong.wu/Projects/BrainLM/CT-CLIP/scripts/test_retrieval.py
