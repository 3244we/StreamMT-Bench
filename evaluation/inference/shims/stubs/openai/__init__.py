api_key = None


class _UnavailableEndpoint:
    @staticmethod
    def create(*args, **kwargs):
        raise RuntimeError('The ASVU equal-sample adapter does not use OpenAI API calls; this is an import stub only.')


Completion = _UnavailableEndpoint
ChatCompletion = _UnavailableEndpoint
Moderation = _UnavailableEndpoint
