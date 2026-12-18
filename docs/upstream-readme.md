# Phase 1
## How to Run
To run the script, execute
`python Phase1/Code/Wrapper.py  --mode [test/train/all_test/all_train/all] [--set [0-999]]`

## Detailed Options Description
- `--mode` controls which directory is searched for input. Modes are as follows:
    - `test` pulls image set specified by `--set` from `Phase1/Data/Test`
    - `train` pulls image set specified by `--set` from `Phase1/Data/Train`
    - `all_test` runs the script on all image sets in `Phase1/Data/Test`
    - `all_test` runs the script on all image sets in `Phase1/Data/Train`
    - `all` runs the script on all image sets

- `--set` takes an integer specifying which set is to be processed and stitched

## Output
All output of the program is stored in `Phase1/Code/Output`
