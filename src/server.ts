import 'dotenv/config';
import fastify, { type FastifyInstance } from 'fastify';
import cors from '@fastify/cors';
import { readFile } from 'node:fs/promises';
import { dirname, join } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { loadConfig } from './config.js';
import { ChatOrchestrator } from './orchestrator.js';
import type { ChatRequestBody, FinalPayload } from './types.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = dirname(__filename);

const isEmptyString = (value: unknown): boolean =>
  typeof value === 'string' && value.trim().length === 0;

export const createServer = async (): Promise<FastifyInstance> => {
  const config = loadConfig();
  const app = fastify({
    logger: {
      level: config.logLevel
    }
  });
  app.log.info({ searchBaseUrl: config.searchBaseUrl }, 'Configured search service');

  await app.register(cors, { origin: true });

  const orchestrator = new ChatOrchestrator(config, app.log);

  app.post('/chat', async (request, reply) => {
    const body = request.body as ChatRequestBody | undefined;
    if (!body || typeof body.message !== 'string' || isEmptyString(body.message)) {
      reply.status(400).send({ error: "'message' is required" });
      return;
    }

    reply.raw.setHeader('Content-Type', 'text/event-stream; charset=utf-8');
    reply.raw.setHeader('Cache-Control', 'no-cache, no-transform');
    reply.raw.setHeader('Connection', 'keep-alive');
    reply.raw.setHeader('X-Accel-Buffering', 'no');
    reply.raw.write(':\n\n');

    const sendEvent = (data: unknown) => {
      reply.raw.write(`data: ${JSON.stringify(data)}\n\n`);
    };

    const abortController = new AbortController();
    const abortFromRequest = () => {
      if (!abortController.signal.aborted) {
        abortController.abort();
      }
    };

    request.raw.on('close', abortFromRequest);
    request.raw.on('error', abortFromRequest);

    try {
      await orchestrator.run(
        {
          message: body.message,
          history: body.history,
          topN: body.topN
        },
        {
          onToken: (token: string) => {
            sendEvent({ type: 'token', content: token });
          },
          onDone: (payload: FinalPayload) => {
            sendEvent({ type: 'final', payload });
          },
          onError: (error: unknown) => {
            const message = error instanceof Error ? error.message : 'Unknown error';
            sendEvent({ type: 'error', error: message });
          }
        },
        { signal: abortController.signal }
      );
    } catch (error) {
      const message = error instanceof Error ? error.message : 'Unexpected error';
      reply.log.error({ err: error }, 'Failed to generate chat response');
      sendEvent({ type: 'error', error: message });
    } finally {
      reply.raw.end();
      request.raw.off('close', abortFromRequest);
      request.raw.off('error', abortFromRequest);
    }
  });

  if (config.devUIEnabled && config.nodeEnv !== 'production') {
    app.get('/local-test', async (_, reply) => {
      const html = await readFile(join(__dirname, 'dev', 'ui.html'), 'utf8');
      reply.type('text/html').send(html);
    });
  }

  return app;
};

const start = async () => {
  const config = loadConfig();
  const app = await createServer();

  try {
    await app.listen({ port: config.port, host: '0.0.0.0' });
    app.log.info({ port: config.port }, 'Chat service listening');
  } catch (error) {
    app.log.error({ err: error }, 'Failed to start chat service');
    process.exit(1);
  }
};

const mainModuleUrl = pathToFileURL(process.argv[1] ?? '').href;
if (import.meta.url === mainModuleUrl) {
  void start();
}
