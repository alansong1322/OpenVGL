from datasets.scannet25k_geometry import ScanNet25KGeometryDataset


class ScanNetDenseGeometryDataset(ScanNet25KGeometryDataset):
    MANIFEST_SCHEMA = "scannet_dense_training_install_v1"
    DATASET_LABEL = "ScanNetDense"
    RELEASE_DESCRIPTION = "dense ScanNet"
