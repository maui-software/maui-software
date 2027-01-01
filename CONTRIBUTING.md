# Contributors Guide
Hello! If you are reading this, you probably desire to
contribute to maui-software. Thank you so much!

Here you can find some steps to contributing with maui.


## Development installation

1. Clone repository.

    ```bash
    git clone https://github.com/maui-software/maui-software.git
    cd ~/maui-software
    ```

2. Install Poetry

    Poetry is the package management tool used for this project.
    Refer to the
    [official website](https://python-poetry.org/docs/#installing-with-pipx)
    for instructions about how to install Poetry.
    A simple way is the following:

    ```bash
    pipx install poetry
    ```

3. Create a virtual environment within Poetry

    ```bash
    poetry env use python3
    ```

4. Install package dependencies

    ```bash
    poetry install --with dev --all-extras
    ```

    The test of the PDF report needs Google Chrome or Chromium. If you do not
    have one of them, install Chrome with:

    ```bash
    poetry run plotly_get_chrome
    ```


## Managing dependencies

If you have to add a new dependency in your development process,
 this dependency should be added using Poetry as follows:

1. Add the dependency to pyproject.toml

    ```bash
    poetry add dependency_name
    ```

    Poetry may write an upper bound, such as `>=2.0,<3.0`. Keep only the lower
    one (`>=2.0`): maui is a library, and a cap blocks newer versions for its
    users.

    * If you want to add a dependency just for development, such as a test
      tool, use the following command:

    ```bash
    poetry add dependency_name --group dev
    ```

    * If you need to remove a dependency, use the following command:

    ```bash
    poetry remove dependency_name
    ```

    If you need a specific version of some dependency, refer to the [official website](https://python-poetry.org/docs/managing-dependencies/).

2. Update poetry.lock

    ```bash
    poetry lock
    ```

3. Install dependencies

    ```bash
    poetry sync --with dev --all-extras
    ```

    Unlike `poetry install`, `poetry sync` also removes the packages that are
    not in `poetry.lock`, so your environment is the same as the one in CI.
    Install nothing in it with `pip`.

## Making changes

Once your changes are done, you should check the __init__.py
file of the module that you are working on.
All the methods of the module should be listed in that file.
If everything is ok, run the following command to install the changes:

```bash
poetry install
```

It is important that all changes are properly tested and work correctly.

## Tests

Run the tests from the root of the repository:

```bash
poetry run pytest                      # all the tests, except the ones that download data
poetry run pytest tests/test_eda.py    # one file
```

For recordings in a test, use `maui.testing.make_synthetic_dataset`, which
writes small files. A new public function also needs a case in
`tests/test_contract.py`.


## Code Style

To ensure maintainability and straightforward understanding of the code,
this project adheres to PEP8 standards. Pull requests will be accepted
only if they pass code style validations by Codacy and Code Rabbit.

The checks that CI runs (ruff, numpydoc lint, mypy and the errors of pylint) are
in `.pre-commit-config.yaml`. Run them with:

```bash
poetry run pre-commit run --all-files
```

ruff also formats the code. To run the same checks on every commit:

```bash
poetry run pre-commit install
```

## Update documentation

After ensuring that the code works without errors, one should verify if
the documentation is correctly updated. To do so, locally,
first navigate to the root directory of the project and run the
following commands:

```bash
cd docs
make clean-generated-rst clean html
```

This will update the documentation and store it locally under
`/maui-software/docs/build/html`.
Verify if the documentation is correct and easy to understand!

## Pull requests and branches

It is not allowed to push new developments right into main branch.
You should create a new branch, commit and push
that new branch and just then create a new Pull request in GitHub.
If the Pull request is accepted, it will be merged into the development branch,
and will be part of the package in the next release.

Every pull request adds an entry to `AI_USAGE.md`, also when no AI was used, and
user-visible changes go in `CHANGELOG.md`.

Remember that the branch name should indicate the objective of that branch.

## New Releases

Once enough changes have been made and it is time to create a new release,
the following steps should be performed:

1. Commit the new version to the development branch

   Change the version in pyproject.toml. The documentation reads it from there.

2. Merge development branch into main branch
3. Create a new tag in github in main branch with the new version
4. Create a new release in github from the created tag

The merge into main updates the documentation, and the release uploads the new
version to PyPI.

IMPORTANT: Only project admins can create new releases.
