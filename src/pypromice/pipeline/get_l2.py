#!/usr/bin/env python
import logging
import os
import sys
from argparse import ArgumentParser
from pathlib import Path

from pypromice.pipeline.aws import AWS
from pypromice.io.write import prepare_and_write


def parse_arguments_l2():
    parser = ArgumentParser(description="AWS L2 processor")

    parser.add_argument('-c', '--config_file', type=str, required=True,
                        help='Path to config (TOML) file')
    parser.add_argument('-i', '--inpath', type=str, required=True,
                        help='Path to input data')
    parser.add_argument('-o', '--outpath', default=None, type=str, required=False,
                        help='Path where to write output')
    parser.add_argument('-d', '--declination_path', type=str, required=True,
                        help='Path to magnetic declination coefficients file')
    parser.add_argument('-v', '--variables', default=None, type=str,
                        required=False, help='File path to variables look-up table')
    parser.add_argument('-m', '--metadata', default=None, type=str,
                        required=False, help='File path to metadata')
    parser.add_argument('--data_issues_path', '--issues', default=None, help="Path to data issues repository")
    parser.add_argument('--write_csv', action='store_true',
                        help='Write CSV files in addition to NetCDF')
    parser.add_argument('--write_10min', action='store_true',
                        help='Write 10-minute resampled output')
    parser.add_argument('--keep_flagged_data', action='store_true',
                        help='Keep the original values of QC-flagged samples '
                             'and write the "<var>_qc" flag variables in the '
                             'mixed-resolution file (default: flagged data '
                             'removed, no flag variables)')
    parser.add_argument('--write_qc_flags', action='store_true',
                        help='Write the "<var>_qc" flag variables in the '
                             'mixed-resolution file while still removing '
                             'flagged data (default: no flag variables)')
    parser.add_argument('--write_60min', action='store_true',
                        help='Write 60-minute resampled output')
    parser.add_argument('--station_config_folder', default=None, type=str,
                        help='Folder with station configuration (TOML) files '
                             '(default: metadata/station_configurations in the '
                             'L0 repository of the config file)')
    args = parser.parse_args()
    return args


def get_l2(config_file: str,
           inpath: str,
           outpath: str | None = None,
           variables: str | None = None,
           metadata: str | None = None,
           data_issues_path: Path | None = None,
           declination_path: Path | None = None,
           write_csv: bool = False,
           write_10min: bool = False,
           write_60min: bool = False,
           keep_flagged_data: bool = False,
           write_qc_flags: bool = False,
           station_config_folder: Path | str | None = None,
) -> AWS:
    """Process PROMICE AWS data to Level 2.

    Loads AWS data from the provided configuration and input path,
    performs Level 1 and Level 2 processing, writes the netcdf 'mixed' file
    to disk and and optionally writes 10min- and hourly resampled files.

    Args:
        config_file: Path to the station TOML configuration file.
        inpath: Path to input data directory or files.
        outpath: Directory where output files are written.
        variables: Path to variables lookup table.
        metadata: Path to metadata file.
        data_issues_path: Path to PROMICE-AWS-data-issues repository.
        write_csv: If True, write CSV output files.
        write_10min: If True, write 10-minute resampled products.
        write_60min: If True, write 60-minute resampled products.
        station_config_folder: Folder with station configuration files. See AWS.

    Returns:
        Processed AWS object containing Level 1 and Level 2 datasets.

    Raises:
        ValueError: If data_issues_path is missing and no default
            repository can be found.
    """

    # Define input path
    station_name = config_file.split('/')[-1].split('.')[0]
    station_path = os.path.join(inpath, station_name)

    # checking that data_issues_path is valid
    if data_issues_path is None:
        data_issues_path = Path("../PROMICE-AWS-data-issues")
        if data_issues_path.exists():
            logging.warning(f"data_issues_path is missing. Using default data issues path: {data_issues_path}")
        else:
            raise ValueError("data_issues_path is missing. Please provide a valid path to the data issues repository")

    aws = AWS(config_file,
              station_path if os.path.exists(station_path) else inpath,
              data_issues_repository=data_issues_path,
              magnetic_declination_file=declination_path,
              var_file=variables,
              meta_file=metadata,
              station_config_folder=station_config_folder)

    # Perform level 1 and 2 processing
    aws.getL1()
    aws.getL2(keep_flagged_data=keep_flagged_data,
              keep_qc_flags=write_qc_flags)

    # Write out level 2
    if outpath is not None:
        if not os.path.isdir(outpath):
            os.mkdir(outpath)
        # Flag variables are only written to the un-resampled file (flag codes
        # cannot be averaged); resampled products are always written from the
        # cleaned data (prepare_and_write applies the flags itself).
        # keep_flagged_data implies flags: kept raw values must not be
        # written unlabeled.
        prepare_and_write(aws.L2,
                          outpath,
                          aws.vars,
                          aws.meta,
                          'mixed',
                          resample=False,
                          write_csv=write_csv,
                          include_qc_flags=keep_flagged_data or write_qc_flags)
        if (aws.L2.attrs['format'] == 'raw') and write_10min:
            prepare_and_write(aws.L2, outpath, aws.vars, aws.meta, '10min',
                              resample=True, write_csv=write_csv)
        # the level 2/tx/*_hour.csv file is used for buffer processing
        # so this file should always be produced
        if (aws.L2.attrs['format'] == 'tx'):
            prepare_and_write(aws.L2, outpath, aws.vars, aws.meta, '60min',
                      resample=True, write_csv=True)
        elif write_60min:
            prepare_and_write(aws.L2, outpath, aws.vars, aws.meta, '60min',
                      resample=True, write_csv=write_csv)
    return aws


def main():
    args = parse_arguments_l2()

    logging.basicConfig(
        format="%(asctime)s; %(levelname)s; %(name)s; %(message)s",
        level=logging.INFO,
        stream=sys.stdout,
    )

    _ = get_l2(
        args.config_file,
        args.inpath,
        args.outpath,
        args.variables,
        args.metadata,
        args.data_issues_path,
        args.declination_path,
        args.write_csv,
        args.write_10min,
        args.write_60min,
        keep_flagged_data=args.keep_flagged_data,
        write_qc_flags=args.write_qc_flags,
        station_config_folder=args.station_config_folder,
    )


if __name__ == "__main__":
    main()
