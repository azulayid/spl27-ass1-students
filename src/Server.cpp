#include <fstream>
#include <iostream>
#include <stdexcept>
#include <utility>
#include "json.hpp"

#include "Server.h"
#include "Model.h"
#include "SchedulingPolicy.h"

using namespace std;
using json = nlohmann::json;

Config Server::readConfig(string configPath) const
{
    std::ifstream input(configPath);
    json config;
    input >> config;

    // All the GPUs have the same block size.
    size_t blockSize = config["block_size"].get<size_t>();
    vector<GPUConfig> gpuConfigs;

    for (auto &gpu : config["gpus"])
    {
        size_t memoryBytes = gpu["memory_bytes"].get<size_t>();
        GPUConfig gpuConfig{memoryBytes};
        gpuConfigs.push_back(gpuConfig);
    }

    vector<ModelConfig> modelConfigs;
    for (auto &model : config["models"])
    {
        string id = model["id"].get<string>();
        size_t embeddingSize = model["embedding_size"].get<size_t>();
        ModelConfig modelConfig{id, embeddingSize};
        modelConfigs.push_back(modelConfig);
    }

    vector<RequestConfig> requestConfigs;
    for (auto &request : config["requests"])
    {
        size_t id = request["id"].get<size_t>();
        string typeStr = request["type"].get<string>();
        if (typeStr != "generative" && typeStr != "text_embedder")
        {
            throw invalid_argument("invalid request type");
        }

        RequestType type = typeStr == "generative" ? RequestType::Generative : RequestType::TextEmbedder;
        string modelId = request["model"].get<string>();
        int admissionCycle = request["cycle"].get<int>();
        string prompt = request["prompt"].get<string>();
        string scriptedOutput = "";
        if (request.count("scripted_output") > 0)
        {
            scriptedOutput = request["scripted_output"].get<string>();
        }

        size_t maxOutputTokens = 0;
        if (request.count("max_output_tokens") > 0)
        {
            maxOutputTokens = request["max_output_tokens"].get<size_t>();
        }

        RequestConfig reqConfig{id, type, modelId, admissionCycle, prompt, scriptedOutput, maxOutputTokens};
        requestConfigs.push_back(reqConfig);
    }

    if (config.count("scheduling_policy") == 0)
    {
        throw invalid_argument("missing scheduling policy");
    }
    
    string policy = config["scheduling_policy"].get<string>();

    return Config{blockSize, gpuConfigs, modelConfigs, requestConfigs, policy};
}

//Rule of 5

Server::Server(std::string configPath)
    : gpus(),
      models(),
      nonSubmittedRequests(),
      waitingRequests(),
      activeRequests(),
      activeRequestGpus(),
      policy(nullptr),
      currentCycle(0)
{
    Config cfg = readConfig(configPath);

    for (std::size_t i = 0; i < cfg.gpus.size(); ++i)
    {
        std::size_t slotsCount = cfg.gpus[i].memoryBytes / cfg.blockSize;
        gpus.emplace_back(slotsCount, cfg.blockSize);
    }

    for (std::size_t i = 0; i < cfg.models.size(); ++i)
    {
        models.push_back(new Model(cfg.models[i].id, cfg.models[i].embeddingSize));
    }

    if (cfg.policy == "arrivalOrder")
    {
        policy = new ArrivalOrderPolicy();
    }
    else if (cfg.policy == "shortestJob")
    {
        policy = new ShortestJobPolicy();
    }
    else if (cfg.policy == "longestPrefix")
    {
        policy = new LongestPrefixPolicy();
    }
    else
    {
        clear();
        throw std::invalid_argument("Unknown scheduling policy: " + cfg.policy);
    }

    for (std::size_t i = 0; i < cfg.requests.size(); ++i)
    {
        const RequestConfig &rc = cfg.requests[i];
        const Model &m = findModelById(rc.modelId);
        if (rc.type == RequestType::Generative)
        {
            nonSubmittedRequests.push_back(
                new GenerativeRequest(static_cast<int>(rc.id), m, rc.admissionCycle,
                                      rc.prompt, rc.scriptedOutput, rc.maxOutputTokens));
        }
        else
        {
            nonSubmittedRequests.push_back(
                new EmbeddingRequest(static_cast<int>(rc.id), m, rc.admissionCycle, rc.prompt));
        }
    }
}

Server::~Server()
{
    clear();
}

Server::Server(const Server &other)
    : gpus(),
      models(),
      nonSubmittedRequests(),
      waitingRequests(),
      activeRequests(),
      activeRequestGpus(),
      policy(nullptr),
      currentCycle(0)
{
    copyFrom(other);
}

Server &Server::operator=(const Server &other)
{
    if (this == &other)
    {
        return *this;
    }
    clear();
    copyFrom(other);
    return *this;
}

Server::Server(Server &&other) noexcept
    : gpus(std::move(other.gpus)),
      models(std::move(other.models)),
      nonSubmittedRequests(std::move(other.nonSubmittedRequests)),
      waitingRequests(std::move(other.waitingRequests)),
      activeRequests(std::move(other.activeRequests)),
      activeRequestGpus(std::move(other.activeRequestGpus)),
      policy(other.policy),
      currentCycle(other.currentCycle)
{
    other.policy = nullptr;
    other.currentCycle = 0;
    other.gpus.clear();
    other.models.clear();
    other.nonSubmittedRequests.clear();
    other.waitingRequests.clear();
    other.activeRequests.clear();
    other.activeRequestGpus.clear();
}

Server &Server::operator=(Server &&other) noexcept
{
    if (this == &other)
    {
        return *this;
    }
    clear();

    gpus = std::move(other.gpus);
    models = std::move(other.models);
    nonSubmittedRequests = std::move(other.nonSubmittedRequests);
    waitingRequests = std::move(other.waitingRequests);
    activeRequests = std::move(other.activeRequests);
    activeRequestGpus = std::move(other.activeRequestGpus);
    policy = other.policy;
    currentCycle = other.currentCycle;

    other.policy = nullptr;
    other.currentCycle = 0;
    other.gpus.clear();
    other.models.clear();
    other.nonSubmittedRequests.clear();
    other.waitingRequests.clear();
    other.activeRequests.clear();
    other.activeRequestGpus.clear();

    return *this;
}

// =====================
// Simulation Flow
// =====================

bool Server::step()
{
    if (nonSubmittedRequests.empty() && waitingRequests.empty() && activeRequests.empty())
    {
        return false;
    }

    // 1. Move arriving requests to waitingRequests (or reject if they can never fit)
    std::vector<Request *> stillPending;
    for (std::size_t i = 0; i < nonSubmittedRequests.size(); ++i)
    {
        Request *req = nonSubmittedRequests[i];
        if (req->getAdmissionCycle() == currentCycle)
        {
            if (!canEverFit(req))
            {
                std::cout << "rejected " << req->getId() << " cycle=" << currentCycle << "\n";
                delete req;
            }
            else
            {
                waitingRequests.push_back(req);
            }
        }
        else
        {
            stillPending.push_back(req);
        }
    }
    nonSubmittedRequests.swap(stillPending);

    // 2. Admission according to scheduling policy
    if (!waitingRequests.empty() && policy != nullptr)
    {
        std::vector<const Request *> eligible(waitingRequests.begin(), waitingRequests.end());
        std::vector<int> order = policy->choose(eligible, gpus);
        std::vector<bool> admitted(waitingRequests.size(), false);

        for (std::size_t k = 0; k < order.size(); ++k)
        {
            std::size_t idx = static_cast<std::size_t>(order[k]);
            Request *req = waitingRequests[idx];

            int bestGpu = -1;
            std::size_t bestCachedBlocks = 0;
            std::size_t bestNeededBlocks = 0;

            for (std::size_t g = 0; g < gpus.size(); ++g)
            {
                std::size_t cachedBlocks = 0;
                std::size_t neededBlocks = countNeededBlocksOnGPU(req, gpus[g], cachedBlocks);
                if (neededBlocks <= gpus[g].availableSlots())
                {
                    if (bestGpu == -1 ||
                        cachedBlocks > bestCachedBlocks ||
                        (cachedBlocks == bestCachedBlocks && neededBlocks < bestNeededBlocks))
                    {
                        bestGpu = static_cast<int>(g);
                        bestCachedBlocks = cachedBlocks;
                        bestNeededBlocks = neededBlocks;
                    }
                }
            }

            if (bestGpu != -1)
            {
                std::size_t chosenIdx = static_cast<std::size_t>(bestGpu);
                std::vector<std::string> cacheable = req->getCacheableTokens();

                // Check if another GPU holds a longer cached prefix of the prompt
                if (!cacheable.empty())
                {
                    const std::string modelId = req->getModel().getId();
                    const std::size_t embSize = req->getModel().getEmbeddingSize();

                    int donorGpu = -1;
                    PrefixMatch longestDonorMatch;
                    longestDonorMatch.matchedTokens = bestCachedBlocks * (gpus[chosenIdx].getBlockSize() / embSize);

                    for (std::size_t g = 0; g < gpus.size(); ++g)
                    {
                        if (g == chosenIdx)
                        {
                            continue;
                        }
                        PrefixMatch m = gpus[g].findLongestCachedPrefix(modelId, embSize, cacheable);
                        if (m.matchedTokens > longestDonorMatch.matchedTokens)
                        {
                            donorGpu = static_cast<int>(g);
                            longestDonorMatch = m;
                        }
                    }

                    if (donorGpu != -1)
                    {
                        gpus[chosenIdx].copyMemoryFromOtherGPU(gpus[static_cast<std::size_t>(donorGpu)],
                                                               longestDonorMatch.blockIds);
                    }
                }

                req->reserveMemory(gpus[chosenIdx]);
                activeRequests.push_back(req);
                activeRequestGpus.push_back(chosenIdx);
                admitted[idx] = true;
            }
        }

        std::vector<Request *> stillWaiting;
        for (std::size_t i = 0; i < waitingRequests.size(); ++i)
        {
            if (!admitted[i])
            {
                stillWaiting.push_back(waitingRequests[i]);
            }
        }
        waitingRequests.swap(stillWaiting);
    }

    // 3. Execute one unit of work for each active request in activation order
    std::vector<Request *> remainingActive;
    std::vector<std::size_t> remainingActiveGpus;

    for (std::size_t i = 0; i < activeRequests.size(); ++i)
    {
        Request *req = activeRequests[i];
        std::size_t gpuIdx = activeRequestGpus[i];

        req->act(gpus[gpuIdx]);

        if (req->finished())
        {
            std::cout << "finished " << req->getId()
                      << " cycle=" << currentCycle
                      << " gpu=" << gpuIdx
                      << ": " << req->getOutput() << "\n";
            req->deallocateMemory(gpus[gpuIdx]);
            delete req;
        }
        else
        {
            remainingActive.push_back(req);
            remainingActiveGpus.push_back(gpuIdx);
        }
    }

    activeRequests.swap(remainingActive);
    activeRequestGpus.swap(remainingActiveGpus);

    currentCycle += 1;
    return true;
}

void Server::serve()
{
    while (step())
    {
    }

    std::size_t totalCacheHits = 0;
    std::size_t totalEvictions = 0;
    for (std::size_t i = 0; i < gpus.size(); ++i)
    {
        totalCacheHits += gpus[i].getCacheHits();
        totalEvictions += gpus[i].getEvictions();
    }

    std::cout << "summary: cycles=" << currentCycle
              << " cache_hits=" << totalCacheHits
              << " evictions=" << totalEvictions << "\n";
}

// =====================
// Private Helpers
// =====================

void Server::clear()
{
    for (std::size_t i = 0; i < nonSubmittedRequests.size(); ++i)
    {
        delete nonSubmittedRequests[i];
    }
    nonSubmittedRequests.clear();

    for (std::size_t i = 0; i < waitingRequests.size(); ++i)
    {
        delete waitingRequests[i];
    }
    waitingRequests.clear();

    for (std::size_t i = 0; i < activeRequests.size(); ++i)
    {
        delete activeRequests[i];
    }
    activeRequests.clear();
    activeRequestGpus.clear();

    delete policy;
    policy = nullptr;

    for (std::size_t i = 0; i < models.size(); ++i)
    {
        delete models[i];
    }
    models.clear();

    gpus.clear();
    currentCycle = 0;
}

void Server::copyFrom(const Server &other)
{
    gpus = other.gpus;
    currentCycle = other.currentCycle;
    activeRequestGpus = other.activeRequestGpus;

    for (std::size_t i = 0; i < other.models.size(); ++i)
    {
        models.push_back(new Model(*other.models[i]));
    }

    if (other.policy != nullptr)
    {
        policy = other.policy->clone();
    }

    for (std::size_t i = 0; i < other.nonSubmittedRequests.size(); ++i)
    {
        const Model &m = findModelById(other.nonSubmittedRequests[i]->getModel().getId());
        nonSubmittedRequests.push_back(other.nonSubmittedRequests[i]->clone(m));
    }

    for (std::size_t i = 0; i < other.waitingRequests.size(); ++i)
    {
        const Model &m = findModelById(other.waitingRequests[i]->getModel().getId());
        waitingRequests.push_back(other.waitingRequests[i]->clone(m));
    }

    for (std::size_t i = 0; i < other.activeRequests.size(); ++i)
    {
        const Model &m = findModelById(other.activeRequests[i]->getModel().getId());
        activeRequests.push_back(other.activeRequests[i]->clone(m));
    }
}

const Model &Server::findModelById(const std::string &id) const
{
    for (std::size_t i = 0; i < models.size(); ++i)
    {
        if (models[i]->getId() == id)
        {
            return *models[i];
        }
    }
    throw std::invalid_argument("Model not found: " + id);
}

bool Server::canEverFit(const Request *req) const
{
    std::size_t maxMem = req->getMaxNeededMemory();
    for (std::size_t i = 0; i < gpus.size(); ++i)
    {
        if (gpus[i].getBlocksForMemory(maxMem) <= gpus[i].getBlocksNum())
        {
            return true;
        }
    }
    return false;
}

std::size_t Server::countNeededBlocksOnGPU(const Request *req, const GPU &gpu,
                                           std::size_t &cachedBlocksCount) const
{
    std::size_t newBlocks = gpu.getBlocksForMemory(req->getNeededMemory(gpu));
    std::size_t idlePrefixBlocks = 0;
    cachedBlocksCount = 0;

    std::vector<std::string> cacheable = req->getCacheableTokens();
    if (!cacheable.empty())
    {
        PrefixMatch match = gpu.findLongestCachedPrefix(
            req->getModel().getId(), req->getModel().getEmbeddingSize(), cacheable);
        cachedBlocksCount = match.blockIds.size();
        for (std::size_t i = 0; i < match.blockIds.size(); ++i)
        {
            if (gpu.isSlotIdle(match.blockIds[i]))
            {
                idlePrefixBlocks += 1;
            }
        }
    }

    return newBlocks + idlePrefixBlocks;
}
