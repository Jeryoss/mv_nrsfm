import os


def ensuredir(path):
    """Creates a folder if it doesn't exist.

    Args:
        path (str): Path to the folder to create.
    """
    if len(path) == 0:
        return
    if not os.path.exists(path):
        os.makedirs(path)


class Struct:
    """A simple class to convert a dictionary into a class with attributes.

    Attributes:
        **entries: Arbitrary keyword arguments representing attributes and their values.
    """

    def __init__(self, **entries):
        """Initializes Struct with given entries as attributes.

        Args:
            **entries: Arbitrary keyword arguments to set as class attributes.
        """
        self.__dict__.update(entries)

    def update(self, **cfg):
        """Updates the attributes of the Struct with given keyword arguments.

        Args:
            **cfg: Arbitrary keyword arguments to update the class attributes.

        Returns:
            Struct: The instance of Struct with updated attributes.
        """
        self.__dict__.update(cfg)
        return self
