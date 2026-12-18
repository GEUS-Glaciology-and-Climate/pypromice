#!/usr/bin/env python
"""
AWS data processing module
"""
import json
import warnings

warnings.simplefilter(action="ignore", category=FutureWarning)

import logging, os
from pathlib import Path
import pandas as pd
import toml
import xarray as xr
from functools import reduce
from importlib import metadata


import pypromice.resources
from pypromice.core.qc.common import combine_first_qc
from pypromice.pipeline.L0toL1 import toL1
from pypromice.pipeline.L1toL2 import toL2
from pypromice.pipeline.L2toL3 import toL3
from pypromice.pipeline import utilities
from pypromice.io import write
from pypromice.io.ingest.l0 import (load_data_files,
                                    load_config
                                    )
from pypromice.io.ingest.git import get_commit_hash_and_check_dirty
from pypromice.io.ingest.magdec import (load_magdec_config,
                                        magdec_config_to_array
                                        )
pd.set_option("display.precision", 2)
xr.set_options(keep_attrs=True)
logger = logging.getLogger(__name__)

# Constants of the station configuration file that are used in the processing
STATION_CONFIG_CONSTANTS = ("lr_clear_c0", "lr_clear_c1", "rh_calibration")


class AWS(object):
    """AWS object to load and process PROMICE AWS data"""

    def __init__(
        self,
        config_file,
        inpath,
        data_issues_repository: Path | str,
        magnetic_declination_file: Path | str,
        var_file=None,
        meta_file=None,
        station_config_folder: Path | str | None = None,
    ):
        """Object initialisation

        Parameters
        ----------
        config_file : str
            Configuration file path
        inpath : str
            Input file path
        data_issues_repository : Path | str
            Data issues repo directory path
        magnetic_declination_file : Path | str
            Magnetic declination coefficients file path
        var_file: str, optional
            Variables look-up table file path. If not given then pypromice's
            variables file is used. The default is None.
        meta_file: str, optional
            Metadata info file path. If not given then pypromice's
            metadata file is used. The default is None.
        station_config_folder: Path | str, optional
            Folder with the station configuration files. If not given then
            "metadata/station_configurations" of the L0 repository holding
            config_file is used ("<repository>/<raw or tx>/config/<file>").
            The default is None.
        """
        assert os.path.isfile(config_file), "cannot find " + config_file
        assert os.path.isdir(inpath), "cannot find " + inpath

        logger.debug(
            "AWS("
            f"config_file={config_file},"
            f" inpath={inpath},"
            f" data_issues_repository={data_issues_repository},"
            f" var_file={var_file},"
            f" meta_file={meta_file}"
            ")"
        )

        # Load config, magnetic declinations, variables CSF standards, and L0 files
        self.vars = pypromice.resources.load_variables(var_file)
        self.meta = pypromice.resources.load_metadata(meta_file)
        self.data_issues_repository = Path(data_issues_repository)

        config_hash = get_commit_hash_and_check_dirty(Path(config_file))
        config_source_string = f"{Path(config_file).name}:{config_hash}"
        inpath_hash = get_commit_hash_and_check_dirty(Path(inpath))
        data_issues_hash = get_commit_hash_and_check_dirty(self.data_issues_repository)
        source_dict = dict(
            pypromice=metadata.version("pypromice"),
            l0_config_file=config_source_string,
            l0_data_root=inpath_hash,
            data_issues=data_issues_hash,
        )
        logger.debug('Source information: %s', source_dict)
        self.meta["source"] = json.dumps(source_dict)

        # Load config file
        config = load_config(config_file, inpath)
        L0 = load_data_files(config)

        # Add the constants of the station configuration file as attributes.
        if station_config_folder is None:
            station_config_folder = (Path(config_file).resolve().parents[2]
                                     / "metadata" / "station_configurations")
        station_config_file = (Path(station_config_folder)
                               / f'{L0[0].attrs["station_id"]}.toml')
        if station_config_file.is_file():
            station_config = toml.load(station_config_file)
            constants = {key: station_config[key]
                         for key in STATION_CONFIG_CONSTANTS if key in station_config}
            for dataset in L0:
                dataset.attrs.update(constants)
        else:
            logger.warning(f"No station configuration file {station_config_file}. "
                           "Using default constants.")

        # Load magnetic declination coefficients
        magdec_file = Path(magnetic_declination_file)
        self.magdec_configs = load_magdec_config(magdec_file)

        self.L0 = []
        for l in L0:
            n = write.getColNames(self.vars, l)
            self.L0.append(utilities.popCols(l, n))

        formats = {dataset.attrs["format"].lower() for dataset in self.L0}
        if "raw" in formats:
            self.format = "raw"
        elif "stm" in formats:
            self.format = "STM"
        elif "tx" in formats:
            self.format = "tx"
        else:
            raise ValueError(f"Unknown formats from l0 datasets: {','.join(formats)}")

        self.L1 = None
        self.L1A = None
        self.L2 = None
        self.L3 = None

    def process(self):
        """Perform L0 to L3 data processing"""
        try:
            logger.info(
                f'Commencing {self.L0.attrs["number_of_booms"]}-boom processing...'
            )
            logger.info(
                f'Commencing {self.L0.attrs["number_of_booms"]}-boom processing...'
            )
        except:
            logger.info(
                f'Commencing {self.L0[0].attrs["number_of_booms"]}-boom processing...'
            )
        self.getL1()
        self.getL2()
        self.getL3()

    def getL1(self):
        """Perform L0 to L1 data processing"""
        logger.info("Level 1 processing...")

        # Populate datasets with basic metadata
        self.L0 = [utilities.addBasicMeta(item, self.vars) for item in self.L0]

        # Retrieve magnetic declination coefficients from config
        self.magdec_coef = magdec_config_to_array(self.magdec_configs,
                                              self.L0[-1].attrs["station_id"])

        # Process datasets to Level 1
        self.L1 = [toL1(item, self.vars, self.magdec_coef) for item in self.L0]

        # Merge Level 1 datasets
        self.L1A = reduce(combine_first_qc, reversed(self.L1))
        self.L1A.attrs["format"] = self.format

    def getL2(self,
              keep_flagged_data: bool = False,
              keep_qc_flags: bool = False):
        """Perform L1 to L2 data processing"""
        logger.info("Level 2 processing...")

        # Process to Level 2
        self.L2 = toL2(
            self.L1A,
            vars_df=self.vars,
            data_flags_dir=self.data_issues_repository / "flags",
            data_adjustments_dir=self.data_issues_repository / "adjustments",
            keep_flagged_data=keep_flagged_data,
            keep_qc_flags=keep_qc_flags,
        )

    def getL3(self,
              keep_flagged_data: bool = False,
              keep_qc_flags: bool = False):
        """Perform L2 to L3 data processing, including resampling and metadata
        and attribute population"""
        logger.info("Level 3 processing...")
        self.L3 = toL3(self.L2,
                       data_adjustments_dir=self.data_issues_repository / "adjustments",
                       keep_flagged_data=keep_flagged_data,
                       keep_qc_flags=keep_qc_flags)
