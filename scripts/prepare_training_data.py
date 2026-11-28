"""Single entry point for downloading, preparing, and checking both datasets."""
import argparse
import download_data
import prepare_data
import verify_data

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--offline', action='store_true', help='Use raw files already on disk')
    args = parser.parse_args()
    if not args.offline:
        download_data.main()
    prepare_data.main()
    verify_data.main()
