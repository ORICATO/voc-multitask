"""Registry compatibility for direct construction of the vendored PResNet."""


def register():
    return lambda backbone: backbone
