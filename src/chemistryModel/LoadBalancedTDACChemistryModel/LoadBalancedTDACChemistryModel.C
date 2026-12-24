/*---------------------------------------------------------------------------*\
  =========                 |
  \\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox
   \\    /   O peration     |
    \\  /    A nd           | www.openfoam.com
     \\/     M anipulation  |
-------------------------------------------------------------------------------
    Copyright (C) 2011-2017 OpenFOAM Foundation
    Copyright (C) 2020-2021,2023 OpenCFD Ltd.
-------------------------------------------------------------------------------
License
    This file is part of OpenFOAM.

    OpenFOAM is free software: you can redistribute it and/or modify it
    under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    OpenFOAM is distributed in the hope that it will be useful, but WITHOUT
    ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
    FITNESS FOR A PARTICULAR PURPOSE.  See the GNU General Public License
    for more details.

    You should have received a copy of the GNU General Public License
    along with OpenFOAM.  If not, see <http://www.gnu.org/licenses/>.

\*---------------------------------------------------------------------------*/

#include "LoadBalancedTDACChemistryModel.H"
#include "UniformField.H"
#include "localEulerDdtScheme.H"
#include "PstreamReduceOps.H"
#include <cmath>

#ifndef LoadBalancedTDACYiGuard_DEFINED
#define LoadBalancedTDACYiGuard_DEFINED
namespace Foam
{
struct LoadBalancedTDACYiGuard
{
    scalar tol = 1e-4;
    bool updateLocalTableForRemoteCells = false;
    label localHits = 0;
    label localRejNf = 0;
    label localRejUnder = 0;
    label localRejOver = 0;
    label lookupLHits = 0;
    label lookupLRejNf = 0;
    label lookupLRejUnder = 0;
    label lookupLRejOver = 0;
    label lookupRHits = 0;
    label lookupRRejNf = 0;
    label lookupRRejUnder = 0;
    label lookupRRejOver = 0;
    scalar minYi = GREAT;
    scalar maxYi = -GREAT;
    label localSolveN = 0;
    scalar localSolveTime = 0;
    label remoteSolveN = 0;
    scalar remoteSolveTime = 0;
    label sendCells = 0;
    label recvCells = 0;
    label remoteAddN = 0;
    scalar remoteAddTime = 0;

    void reset(const scalar t, const bool updRemote)
    {
        tol = t;
        updateLocalTableForRemoteCells = updRemote;
        localHits = localRejNf = localRejUnder = localRejOver = 0;
        lookupLHits = lookupLRejNf = lookupLRejUnder = lookupLRejOver = 0;
        lookupRHits = lookupRRejNf = lookupRRejUnder = lookupRRejOver = 0;
        minYi = GREAT;
        maxYi = -GREAT;
        localSolveN = remoteSolveN = sendCells = recvCells = remoteAddN = 0;
        localSolveTime = remoteSolveTime = remoteAddTime = 0;
    }
};

inline LoadBalancedTDACYiGuard& loadBalancedTDACYiGuard()
{
    static LoadBalancedTDACYiGuard guard;
    return guard;
}
}
#endif



template<class ReactionThermo, class ThermoType>
Foam::LoadBalancedTDACChemistryModel<ReactionThermo, ThermoType>
::LoadBalancedTDACChemistryModel
(
    ReactionThermo& thermo
)
:
    TDACChemistryModel<ReactionThermo, ThermoType>(thermo)
{
    // Create the table for the remote cell computation
    tabulationRemote_ =
    chemistryTabulationMethod<ReactionThermo, ThermoType>::New
    (
        *this,
        *this
    );

    auto dict = this->subDictOrAdd("LoadBalancedTDACCoeffs");

    maxIterUpdate_ = dict.template getOrDefault<label>("updateIter",0);
    Info << "updateIter: "<<maxIterUpdate_<<endl;

    // Set iter to maxIterUpdate to force update in the first iteration
    iter_ = maxIterUpdate_;


    // Initialize cell list
    tmp<volScalarField> trho(this->thermo().rho());
    const scalarField& rho = trho();

    cellDataField_.reserve(rho.size());

    // Number of additional properties stored in phiq.
    // Default is pressure and temperatur, if variableTimeStep is active
    // deltaT is added as well
    label nAdditions = 2;
    if (this->tabulation_->variableTimeStep())
        nAdditions = 3;

    forAll(rho,celli)
    {
        TDACDataContainer cData(this->nSpecie_,nAdditions);
        cellDataField_.append(cData);
    }
}


template<class ReactionThermo, class ThermoType>
void Foam::LoadBalancedTDACChemistryModel<ReactionThermo, ThermoType>::addCell
(
    DynamicList<TDACDataContainer*>& cellList,
    const scalarField& phiq,
    const scalar& T,
    const scalar& p,
    const scalar& rho,
    const scalar& deltaT,
    const label& celli
)
{
    label MyProcNo = Pstream::myProcNo();

    // Checkout the cData container from the field
    TDACDataContainer& cData = cellDataField_[celli];

    cData.phiq() = phiq;

    cData.T() = T;

    cData.p() = p;

    cData.rho() = rho;

    cData.deltaT() = deltaT;

    cData.deltaTChem() = this->deltaTChem_[celli];

    cData.proc() = MyProcNo;

    cData.cellID() = celli;

    cellList.append(&cData);

    cellsToSolve_++;
}


template<class ReactionThermo, class ThermoType>
void Foam::LoadBalancedTDACChemistryModel<ReactionThermo, ThermoType>
::cellsToSend
(
    const DynamicList<TDACDataContainer*>& cellList,
    const scalar cpuTimeToSend,
    const label& start,
    label& end
)
{
    end = cellList.size();
    scalar cpuTime = 0;
    
    // go from start index and add as many particles until the cpuTimeToSend
    // is reached
    for (label i=start; i < cellList.size(); i++)
    {
        if (cpuTime >= cpuTimeToSend)
        {
            end = i;
            break;
        }

        cpuTime += cellList[i]->cpuTime()+cellList[i]->addToTableCpuTime();
    }
}


template<class ReactionThermo, class ThermoType>
void Foam::LoadBalancedTDACChemistryModel<ReactionThermo, ThermoType>
::updateProcessorBalancing()
{
    // Number of processors 
    const scalar numProcs = Pstream::nProcs();

    auto sortedCpuTimeOnProcessors = getSortedCPUTimesOnProcessor();

    // calculate average time spent on each cpu
    scalar averageCpuTime = 0;
    forAll(sortedCpuTimeOnProcessors,i)
    {
        averageCpuTime += sortedCpuTimeOnProcessors[i].first;
    }
    averageCpuTime /= numProcs;

    // list of the distributed load for all processors
    List<DynamicList<sendDataStruct>> distributedLoadAllProcs(numProcs);
    
    // list of processors to receive data from
    List<DynamicList<label>> receiveDataFromProc(numProcs);

    // balance the load by calculating the percentages to be send 
    forAll(sortedCpuTimeOnProcessors,i)
    {
        const label procI = sortedCpuTimeOnProcessors[i].second[0];

        // List of processors to send information to
        DynamicList<sendDataStruct>& sendLoadList = 
            distributedLoadAllProcs[procI];
        
        // Reserve space
        sendLoadList.reserve
        (
            std::floor(0.5*(numProcs-i))
        );


        // Total time cpu time on procI -- including time to solve ODE and 
        // adding to the table
        const scalar cpuTimeProcI = sortedCpuTimeOnProcessors[i].first;
        
        scalar cpuTimeOverhead = cpuTimeProcI - averageCpuTime;

        if (cpuTimeOverhead < 0)
            continue;

        // Loop over the other processors and distribute the load
        // in reverse order
        for (label k=numProcs-1; k > 0; k--)
        {
            const label procK = sortedCpuTimeOnProcessors[k].second[0];
            
            const scalar cpuTimeProcK = sortedCpuTimeOnProcessors[k].first;
            
            const scalar capacityOfProcK = averageCpuTime - cpuTimeProcK;
            
            if (capacityOfProcK <= 0)
                continue;
            
            const scalar newCapacity = capacityOfProcK - cpuTimeOverhead;
            
            // Only send information to procK if it is larger than 2% of the
            // total average cell time
            if ((std::min(capacityOfProcK,cpuTimeOverhead)/cpuTimeProcI) < 0.02)
                continue;

            if (newCapacity > 0)
            {                
                // add the cpuTimeOverhead to the load of this processor
                sortedCpuTimeOnProcessors[k].first += cpuTimeOverhead;
                sortedCpuTimeOnProcessors[i].first -= cpuTimeOverhead;
                
                // Processor procI sends information to procK
                // Therefore the receive data list of procK has to be updated
                receiveDataFromProc[procK].reserve(0.5*numProcs);
                receiveDataFromProc[procK].append(procI);

                sendLoadList.append
                (
                    sendDataStruct
                    (
                        cpuTimeOverhead,
                        procK
                    )
                );

                cpuTimeOverhead = 0;

                break;
            }
            else
            {
                sortedCpuTimeOnProcessors[k].first += capacityOfProcK;
                sortedCpuTimeOnProcessors[i].first -= capacityOfProcK;
                cpuTimeOverhead -= capacityOfProcK;

                // Processor procI sends information to procK
                // Therefore the receive data list of procK has to be updated
                receiveDataFromProc[procK].reserve(0.5*numProcs);
                receiveDataFromProc[procK].append(procI);
                
                sendLoadList.append
                (
                    sendDataStruct
                    (
                        capacityOfProcK,
                        sortedCpuTimeOnProcessors[k].second[0]
                    )
                );
            }
        }
    }

    sendAndReceiveData_.first() = distributedLoadAllProcs[Pstream::myProcNo()];
    sendAndReceiveData_.second() = receiveDataFromProc[Pstream::myProcNo()];

    // Create send and receive lists
    sendToProcessor_.resize(Pstream::nProcs());
    receiveFromProcessor_.resize(Pstream::nProcs());

    // Set all to false
    forAll(sendToProcessor_,i)
    {
        sendToProcessor_[i] = false;
        receiveFromProcessor_[i] = false;
    }

    for (auto& sendInfoData : sendAndReceiveData_.first())
    {
        sendToProcessor_[sendInfoData.toProc] = true;
    }

    for (label procID : sendAndReceiveData_.second())
    {
        receiveFromProcessor_[procID] = true;
    }
}


template<class ReactionThermo, class ThermoType>
Foam::List<std::pair<scalar,Foam::List<scalar>>> 
Foam::LoadBalancedTDACChemistryModel<ReactionThermo, ThermoType>
::getSortedCPUTimesOnProcessor() const
{
    // Number of processors 
    const scalar numProcs = Pstream::nProcs();
        
    // Gather the data from all processors
    List<List<scalar>> cpuTimeOnProcessors(numProcs);
    cpuTimeOnProcessors[Pstream::myProcNo()].resize(4);
    cpuTimeOnProcessors[Pstream::myProcNo()][0] = totalCpuTime_;
    cpuTimeOnProcessors[Pstream::myProcNo()][1] = cellsToSolve_;
    cpuTimeOnProcessors[Pstream::myProcNo()][2] = addToTableCpuTime_;
    cpuTimeOnProcessors[Pstream::myProcNo()][3] = searchISATCpuTime_;


    Pstream::gatherList(cpuTimeOnProcessors);
    Pstream::scatterList(cpuTimeOnProcessors);

    // use std::pair for std::sort algorithm
    // Data structure is:
    // List[index].first:  CPU time required for last time step
    // List[index].second: Returns a List<scalar> with:
    //                       List[0]: processor ID
    //                       List[1]: Number of cells to compute 
    //                       List[2]: Time to add cells to table
    List<std::pair<scalar,List<scalar>>> sortedCpuTimeOnProcessors(numProcs);
    
    forAll(sortedCpuTimeOnProcessors,i)
    {
        sortedCpuTimeOnProcessors[i].first = cpuTimeOnProcessors[i][0];
        sortedCpuTimeOnProcessors[i].second.resize(4);
        sortedCpuTimeOnProcessors[i].second[0] = i;
        sortedCpuTimeOnProcessors[i].second[1] = cpuTimeOnProcessors[i][1];
        sortedCpuTimeOnProcessors[i].second[2] = cpuTimeOnProcessors[i][2];
        sortedCpuTimeOnProcessors[i].second[3] = cpuTimeOnProcessors[i][3];
    }
    
    // sort using std::sort()
    // first entry has largest cpu time --> descending order
    std::stable_sort
    (
        sortedCpuTimeOnProcessors.begin(), 
        sortedCpuTimeOnProcessors.end(),
        std::greater<std::pair<scalar,List<scalar>>>()
    );

    return sortedCpuTimeOnProcessors;
}


template<class ReactionThermo, class ThermoType>
void Foam::LoadBalancedTDACChemistryModel<ReactionThermo, ThermoType>
::updateTotalCpuTime
(
    const DynamicList<TDACDataContainer*>& cellList
)
{
    // Calculate the total time spent solving the particles on this processor
    totalCpuTime_  = 0;
    addToTableCpuTime_ = 0;
    for (const auto& cDataPtr : cellList)
    {
        addToTableCpuTime_ += cDataPtr->addToTableCpuTime();
        totalCpuTime_ += (cDataPtr->cpuTime()+cDataPtr->addToTableCpuTime());
    }
}


template<class ReactionThermo, class ThermoType>
void Foam::LoadBalancedTDACChemistryModel<ReactionThermo, ThermoType>::solveCell
(
    TDACDataContainer& cData
)
{
    // Store total time waiting to attribute to add or grow
    scalar timeTmp = clockTime_.timeIncrement();

    // Note: first nSpecie entries are the Yi values in phiq
    Field<scalar>& c = cData.c();
    Field<scalar>& c0 = cData.c0();
    for (label i=0; i<this->nSpecie_; i++)
    {
        c[i] = max(cData.rho()*cData.phiq()[i]/this->specieThermo_[i].W(), scalar(0));
        c0[i] = c[i];
    }

    const bool reduced = this->mechRed()->active();

    scalar timeLeft = cData.deltaT();

    scalar reduceMechCpuTime_ = 0;


    if (reduced)
    {
        // Reduce mechanism change the number of species (only active)
        this->mechRed()->reduceMechanism(c, cData.T(), cData.p());
        scalar timeIncr = clockTime_.timeIncrement();
        reduceMechCpuTime_ += timeIncr;
        timeTmp += timeIncr;
        nSpecieReduced_ = this->nSpecie_;
    }

    // Calculate the chemical source terms
    while (timeLeft > SMALL)
    {
        scalar dt = timeLeft;
        if (reduced)
        {
            // completeC_ used in the overridden ODE methods
            // to update only the active species
            this->completeC_ = c;

            // Solve the reduced set of ODE
            this->solve
            (
                this->simplifiedC_, cData.T(), cData.p(), dt, cData.deltaTChem()
            );

            for (label i=0; i<this->NsDAC_; ++i)
            {
                c[this->simplifiedToCompleteIndex_[i]] = this->simplifiedC_[i];
            }
        }
        else
        {
            this->solve(c, cData.T(), cData.p(), dt, cData.deltaTChem());
        }
        timeLeft -= dt;
    }

    // Clip to non-negative: prevent tiny negative ODE outputs from accumulating
    // in RR_ and ISAT leaves (matches LoadBalancedChemistryModel clip patch)
    for (label i=0; i<this->nSpecie_; i++)
    {
        c[i] = max(c[i], scalar(0));
    }

    {
        scalar timeIncr = clockTime_.timeIncrement();
        solveChemistryCpuTime_ += timeIncr;
    }

    // When operations are done and if mechanism reduction is active,
    // the number of species (which also affects nEqns) is set back
    // to the total number of species (stored in the this->mechRed object)
    if (reduced)
    {
        this->nSpecie_ = this->mechRed()->nSpecie();
    }
}


template<class ReactionThermo, class ThermoType>
void Foam::LoadBalancedTDACChemistryModel<ReactionThermo, ThermoType>
::solveCellList
(
    UList<TDACDataContainer*>& cellList,
    const bool isLocal
)
{
    for (TDACDataContainer* cDataPtr : cellList)
    {
        // Check if it now can be found in table
        // this is possible if a previous cell computed this result
        if (lookUpCellInTable(*cDataPtr,isLocal))
            continue;

        // We cannot use here cpuTimeIncrement() of OpenFOAM as this 
        // returns only measurements in 100Hz or 1000Hz intervals depending
        // on the installed kernel 
        auto start = std::chrono::high_resolution_clock::now();

        solveCell
        (
            *cDataPtr
        );

        auto end = std::chrono::high_resolution_clock::now();
        
        auto duration =
            (std::chrono::duration_cast<std::chrono::microseconds>(end-start));

        // Add the time required to solve this particle to the list 
        // as seconds
        const scalar solveSec = duration.count()*1.0E-6;
        cDataPtr->cpuTime() = solveSec;

        LoadBalancedTDACYiGuard& guard = loadBalancedTDACYiGuard();
        if (isLocal)
        {
            guard.localSolveN++;
            guard.localSolveTime += solveSec;
        }
        else
        {
            guard.remoteSolveN++;
            guard.remoteSolveTime += solveSec;
        }

        // Add to table
        // Does not recompute the reduced reaction mechanism as it was just 
        // computed for this cell in solveCell()
        addCellToTable(*cDataPtr,isLocal,false);
    }
}


template<class ReactionThermo, class ThermoType>
bool Foam::LoadBalancedTDACChemistryModel<ReactionThermo, ThermoType>
::lookUpCellInTable
(
    TDACDataContainer& cData,
    const bool isLocal
)
{
    chemistryTabulationMethod<ReactionThermo, ThermoType>* tabPtr;
    if (isLocal)
        tabPtr = this->tabulation_.get();
    else
        tabPtr = this->tabulationRemote_.get();

    if 
    (
        tabPtr->active() 
     && tabPtr->retrieve(cData.phiq(), Rphiq_)
    )
    {
        // Reject non-finite or grossly unphysical ISAT extrapolations and
        // fall back to exact solve; clamp tiny roundoff noise to [0, 1].
        LoadBalancedTDACYiGuard& guard = loadBalancedTDACYiGuard();
        const scalar yiTol = guard.tol;
        bool sawNf = false;
        bool sawUnder = false;
        bool sawOver = false;
        for (label i=0; i<this->nSpecie(); ++i)
        {
            const scalar yi = Rphiq_[i];
            if (!std::isfinite(yi))
            {
                sawNf = true;
                continue;
            }
            if (yi < guard.minYi) guard.minYi = yi;
            if (yi > guard.maxYi) guard.maxYi = yi;
            if (yi < -yiTol)
            {
                sawUnder = true;
            }
            else if (yi > 1.0 + yiTol)
            {
                sawOver = true;
            }
        }
        if (sawNf || sawUnder || sawOver)
        {
            if (isLocal)
            {
                if (sawNf) guard.lookupLRejNf++;
                else if (sawUnder) guard.lookupLRejUnder++;
                else guard.lookupLRejOver++;
            }
            else
            {
                if (sawNf) guard.lookupRRejNf++;
                else if (sawUnder) guard.lookupRRejUnder++;
                else guard.lookupRRejOver++;
            }
            return false;
        }
        if (isLocal) guard.lookupLHits++;
        else guard.lookupRHits++;

        // Note: first nSpecie entries are the Yi values in phiq
        Field<scalar>& c = cData.c();
        Field<scalar>& c0 = cData.c0();
        for (label i=0; i<this->nSpecie_; i++)
        {
            c0[i] = max(cData.rho()*cData.phiq()[i]/this->specieThermo_[i].W(), scalar(0));
        }

        // Retrieved solution stored in Rphiq_
        for (label i=0; i<this->nSpecie(); ++i)
        {
            const scalar yiClamped = min(max(Rphiq_[i], scalar(0)), scalar(1));
            c[i] = cData.rho()*yiClamped/this->specieThermo_[i].W();
        }
        return true;
    }

    return false;
}


template<class ReactionThermo, class ThermoType>
void Foam::LoadBalancedTDACChemistryModel<ReactionThermo, ThermoType>
::addCellToTable
(
    const TDACDataContainer& cData,
    const bool isLocal,
    const bool requiresRecomputeReducedMech
)
{
    chemistryTabulationMethod<ReactionThermo, ThermoType>* tabPtr;

    if (isLocal)
        tabPtr = this->tabulation_.get();
    else
        tabPtr = this->tabulationRemote_.get();

    // We cannot use here cpuTimeIncrement() of OpenFOAM as this 
    // returns only measurements in 100Hz or 1000Hz intervals depending
    // on the installed kernel 
    auto start = std::chrono::high_resolution_clock::now();

    const auto& c = cData.c();

    // Not sure if this is necessary
    Rphiq_ = Zero;

    forAll(c, i)
    {
        Rphiq_[i] = max(c[i]/cData.rho()*this->specieThermo_[i].W(), scalar(0));
    }
    if (tabPtr->variableTimeStep())
    {
        Rphiq_[Rphiq_.size()-3] = cData.T();
        Rphiq_[Rphiq_.size()-2] = cData.p();
        Rphiq_[Rphiq_.size()-1] = cData.deltaT();
    }
    else
    {
        Rphiq_[Rphiq_.size()-2] = cData.T();
        Rphiq_[Rphiq_.size()-1] = cData.p();
    }

    clockTime_.timeIncrement();

    // If tabulation is used, we add the information computed here to
    // the stored points (either expand or add)
    // Use a temporary buffer so retrieve() does not overwrite the exact
    // solved Rphiq_ vector before tabPtr->add().
    scalarField tmpRphiq(Rphiq_.size(), Zero);
    if 
    (
        tabPtr->active() 
        && !tabPtr->retrieve(cData.phiq(), tmpRphiq)
    )
    {
        if (this->mechRed()->active())
        {
            if (requiresRecomputeReducedMech)
                this->mechRed_->reduceMechanism(c, cData.T(), cData.p());
            else
                this->setNSpecie(nSpecieReduced_);
        }

        label growOrAdd =
            tabPtr->add
            (
                cData.phiq(), Rphiq_, cData.rho(), cData.deltaT()
            );

        // Only collect information for local cells
        if (isLocal)
        {
            const label celli = cData.cellID();

            auto end = std::chrono::high_resolution_clock::now();
            auto duration =
                (
                    std::chrono::duration_cast<std::chrono::microseconds>
                    (end-start)
                );
            // Add the time to the cell data container
            cData.setAddToTableCpuTime(duration.count()*1.0E-6);

            if (growOrAdd)
            {
                this->setTabulationResultsAdd(celli);
                addNewLeafCpuTime_ += clockTime_.timeIncrement();
            }
            else
            {
                this->setTabulationResultsGrow(celli);
                growCpuTime_ += clockTime_.timeIncrement();
            }
        }
    
        // When operations are done and if mechanism reduction is active,
        // the number of species (which also affects nEqns) is set back
        // to the total number of species (stored in the this->mechRed object)
        if (this->mechRed()->active())
        {
            this->nSpecie_ = this->mechRed()->nSpecie();
        }
    }
}


template<class ReactionThermo, class ThermoType>
template<class DeltaTType>
Foam::scalar Foam::LoadBalancedTDACChemistryModel<ReactionThermo, ThermoType>
::solve
(
    const DeltaTType& deltaT
)
{
    // List of cells that need to be solved
    DynamicList<TDACDataContainer*> cellList(cellDataField_.size());

    cellsToSolve_ = 0;

    // Increment counter of time-step
    this->timeSteps_++;

    const bool reduced = this->mechRed()->active();

    label nAdditionalEqn = (this->tabulation_->variableTimeStep() ? 1 : 0);

    basicSpecieMixture& composition = this->thermo().composition();

    // CPU time analysis
    clockTime_= clockTime();
    clockTime_.timeIncrement();
    reduceMechCpuTime_ = 0;
    addNewLeafCpuTime_ = 0;
    growCpuTime_ = 0;
    solveChemistryCpuTime_ = 0;
    searchISATCpuTime_ = 0;

    this->resetTabulationResults();

    // Reset per-step ISAT bounds guard diagnostics (configurable via
    // LoadBalancedTDACCoeffs.isatYiTol, default 1e-4;
    // LoadBalancedTDACCoeffs.updateLocalTableForRemoteCells, default false).
    const scalar isatYiTol =
        this->found("LoadBalancedTDACCoeffs")
      ? this->subDict("LoadBalancedTDACCoeffs").template getOrDefault<scalar>
        (
            "isatYiTol",
            1e-4
        )
      : scalar(1e-4);
    const bool updRemoteTable =
        this->found("LoadBalancedTDACCoeffs")
      ? this->subDict("LoadBalancedTDACCoeffs").template getOrDefault<bool>
        (
            "updateLocalTableForRemoteCells",
            false
        )
      : false;
    LoadBalancedTDACYiGuard& yiGuard = loadBalancedTDACYiGuard();
    yiGuard.reset(isatYiTol, updRemoteTable);

    // Average number of active species
    scalar nActiveSpecies = 0;
    scalar nAvg = 0;

    BasicChemistryModel<ReactionThermo>::correct();

    scalar deltaTMin = GREAT;

    if (!this->chemistry_)
    {
        return deltaTMin;
    }

    tmp<volScalarField> trho(this->thermo().rho());
    const scalarField& rho = trho();

    const scalarField& T = this->thermo().T();
    const scalarField& p = this->thermo().p();

    scalarField c(this->nSpecie_);
    scalarField c0(this->nSpecie_);

    // Composition vector (Yi, T, p)
    scalarField phiq(this->nEqns() + nAdditionalEqn);

    Rphiq_.resize(this->nEqns() + nAdditionalEqn);

    forAll(rho, celli)
    {
        const scalar rhoi = rho[celli];
        scalar pi = p[celli];
        scalar Ti = T[celli];

        // Skip cold cells below Treact (matches LoadBalancedChemistryModel)
        // to avoid polluting ISAT trees and wasting MPI streaming.
        if (Ti <= this->Treact_)
        {
            for (label i=0; i<this->nSpecie_; i++)
            {
                this->RR_[i][celli] = 0;
            }
            continue;
        }

        for (label i=0; i<this->nSpecie_; i++)
        {
            const volScalarField& Yi = this->Y_[i];
            const scalar YiVal = max(Yi[celli], scalar(0));
            c[i] = rhoi*YiVal/this->specieThermo_[i].W();
            c0[i] = c[i];
            phiq[i] = YiVal;
        }
        phiq[this->nSpecie()] = Ti;
        phiq[this->nSpecie() + 1] = pi;
        if (this->tabulation_->variableTimeStep())
        {
            phiq[this->nSpecie() + 2] = deltaT[celli];
        }

        // Not sure if this is necessary
        Rphiq_ = Zero;

        clockTime_.timeIncrement();

        // When tabulation is active (short-circuit evaluation for retrieve)
        // It first tries to retrieve the solution of the system with the
        // information stored through the tabulation method
        bool validRetrieve = false;
        if
        (
            this->tabulation_->active()
         && this->tabulation_->retrieve(phiq, Rphiq_)
        )
        {
            // Validate retrieved ISAT composition before accepting hit
            const scalar yiTol = yiGuard.tol;
            bool sawNf = false;
            bool sawUnder = false;
            bool sawOver = false;
            for (label i=0; i<this->nSpecie(); ++i)
            {
                const scalar yi = Rphiq_[i];
                if (!std::isfinite(yi))
                {
                    sawNf = true;
                    continue;
                }
                if (yi < yiGuard.minYi) yiGuard.minYi = yi;
                if (yi > yiGuard.maxYi) yiGuard.maxYi = yi;
                if (yi < -yiTol)
                {
                    sawUnder = true;
                }
                else if (yi > 1.0 + yiTol)
                {
                    sawOver = true;
                }
            }
            if (sawNf || sawUnder || sawOver)
            {
                if (sawNf) yiGuard.localRejNf++;
                else if (sawUnder) yiGuard.localRejUnder++;
                else yiGuard.localRejOver++;
                validRetrieve = false;
            }
            else
            {
                yiGuard.localHits++;
                validRetrieve = true;
            }
        }

        if (validRetrieve)
        {
            // Retrieved solution stored in Rphiq_ (clamped to [0, 1])
            for (label i=0; i<this->nSpecie(); ++i)
            {
                const scalar yiClamped = min(max(Rphiq_[i], scalar(0)), scalar(1));
                c[i] = rhoi*yiClamped/this->specieThermo_[i].W();
            }

            searchISATCpuTime_ += clockTime_.timeIncrement();

            deltaTMin = min(this->deltaTChem_[celli], deltaTMin);
            this->deltaTChem_[celli] =
                min(this->deltaTChem_[celli], this->deltaTChemMax_);
        
            // Set the RR vector (used in the solver)
            for (label i=0; i<this->nSpecie_; ++i)
            {
                this->RR_[i][celli] =
                    (c[i] - c0[i])*this->specieThermo_[i].W()/deltaT[celli];
            }
        }
        // This position is reached when tabulation is not used OR
        // if the solution is not retrieved.
        // In the latter case, it adds the information for later compuation
        // with the load balanced method
        else
        {
            addCell(cellList,phiq,Ti,pi,rhoi,deltaT[celli],celli);
        }
    }

    // Update total cpu time based on the current cell list
    updateTotalCpuTime(cellList); 

    // ========================================================================
    // Solve for cells that were not found in the table
    // ========================================================================

    // If it is solved the first time, computational statistics have to be 
    // gathered first
    if (firstTime_)
    {
        solveCellList(cellList,true);
        firstTime_ = false;
    }
    else
    {
        if (iter_++ >= maxIterUpdate_)
        {
            updateProcessorBalancing();
            iter_ = 0;
        }

        const List<sendDataStruct>& sendDataInfo = sendAndReceiveData_.first();
        const List<label>& recvProc = sendAndReceiveData_.second();
        
        // indices of the reactCellList to create the sub lists to send 
        label start = 0;
        
        // Send all particles 
        for (auto& sendDataInfoI : sendDataInfo)
        {
            const scalar cpuTimeToSend = sendDataInfoI.cpuTimeToSend;
            const label toProc = sendDataInfoI.toProc;
            
            label end = cellList.size();

            cellsToSend
            (
                cellList,
                cpuTimeToSend,
                start,
                end
            );
            
            // send particles 
            UOPstream toBuffer
            (
                pBufs_.commsType(),
                toProc,
                pBufs_.sendBuffer(toProc),
                pBufs_.tag(),
                pBufs_.comm(),
                false
            );

            label dataSize = end - start;
            toBuffer << dataSize;
            for (label i=start; i < end; i++)
            {
                toBuffer << *(cellList[i]);
            }
            
            start = end;
        }
        
        // Set local to compute particle list
        SubList<TDACDataContainer*> localToComputeCells
        (
            cellList,
            cellList.size()-start,
            start
        );

        pBufs_.finishedSends(sendToProcessor_,receiveFromProcessor_);

        DynamicList<TDACDataContainer> processorCells;
        
        List<label> receivedDataSizes(recvProc.size());
        
        // Read the received information
        forAll(recvProc,i)
        {
            label receiveBufferPosition=0;
            label procI = recvProc[i];
            UIPstream fromBuffer
            (
                pBufs_.commsType(),
                procI,
                pBufs_.recvBuffer(procI),
                receiveBufferPosition,
                pBufs_.tag(),
                pBufs_.comm(),
                false
            );

            label dataSize;
            fromBuffer >> dataSize;
            receivedDataSizes[i] = dataSize;
            processorCells.reserve(processorCells.size()+dataSize);
            
            for (label k=0; k < dataSize; k++)
            {
                TDACDataContainer p(fromBuffer);
                processorCells.append(std::move(p));
            }
        }    

        // We need to create a pointer list for the solveCellList function
        List<TDACDataContainer*> processorCellsPtr
        (
            processorCells.size(), nullptr
        );

        // We cannot create this pointer list in the for loop before, as each
        // resize of the dynamic list will invalidate the pointers. 
        forAll(processorCells,i)
        {
            processorCellsPtr[i] = &processorCells[i];
        }
        yiGuard.recvCells = processorCells.size();
        yiGuard.sendCells = start;

        // Solve the local cells first
        solveCellList(localToComputeCells,true);

        // Solve the chemistry on processor particles
        solveCellList(processorCellsPtr,false);

        // Send the information back 
        // Note: Now the processors to which we originally had send informations
        //       are the ones we receive from and vice versa 
        
        pBufs_.switchSendRecv();
        
        label pI = 0;
        
        forAll(recvProc,i)
        {
            label procI = recvProc[i];
            UOPstream toBuffer
            (
                pBufs_.commsType(),
                procI,
                pBufs_.sendBuffer(procI),
                pBufs_.tag(),
                pBufs_.comm(),
                false
            );
            
            toBuffer << receivedDataSizes[i];
            
            for (label k=0; k < receivedDataSizes[i]; k++)
                toBuffer << processorCells[pI++];
        }

        pBufs_.finishedSends();
        
        start = 0;
        label end = 0;
        // Receive the particles
        // --> now the sendDataInfo becomes the receive info
        for (auto& sendDataInfoI : sendDataInfo)
        {
            const label fromProc = sendDataInfoI.toProc;

            // send particles 
            label receiveBufferPosition=0;
            label dataSize;
            UIPstream fromBuffer
            (
                pBufs_.commsType(),
                fromProc,
                pBufs_.recvBuffer(fromProc),
                receiveBufferPosition,
                pBufs_.tag(),
                pBufs_.comm(),
                false
            );

            fromBuffer >> dataSize;
            
            end = start + dataSize;
            
            for (label i=start; i < end; i++)
                fromBuffer >> *(cellList[i]);
            
            start = end;
        }

        // Switch sendAndRecv back
        pBufs_.switchSendRecv();

        // =====================================================================
        //                      Update Table for Remote cells
        // =====================================================================

        if (yiGuard.updateLocalTableForRemoteCells)
        {
            // Remote cells are indices [0, end): SubList takes (list, size, start)
            SubList<TDACDataContainer*> remoteComputedCells
            (
                cellList,
                end,
                0
            );

            auto rStart = std::chrono::high_resolution_clock::now();
            for (const auto& cDataPtr : remoteComputedCells)
            {
                // dereference pointer
                const auto& cData = *cDataPtr;

                // Add cell to ISAT table and log CPU time
                addCellToTable(cData,true);
                yiGuard.remoteAddN++;
            }
            auto rEnd = std::chrono::high_resolution_clock::now();
            yiGuard.remoteAddTime =
                std::chrono::duration_cast<std::chrono::microseconds>(rEnd-rStart).count()*1.0E-6;
        }
    }

    // ========================================================================
    //                      Update Reaction Rate
    // ========================================================================

    for (const auto& cDataPtr : cellList)
    {
        // dereference pointer
        const auto& cData = *cDataPtr;

        const label celli = cData.cellID();

        const auto& c = cData.c();
        const auto& c0 = cData.c0();

        deltaTMin = min(this->deltaTChem_[celli], deltaTMin);

        this->deltaTChem_[celli] =
            min(this->deltaTChem_[celli], this->deltaTChemMax_);

        // Set the RR vector (used in the solver)
        for (label i=0; i<this->nSpecie_; ++i)
        {
            this->RR_[i][celli] =
                (c[i] - c0[i])*this->specieThermo_[i].W()/deltaT[celli];
        }
    }

    if (this->mechRed_->log() || this->tabulation_->log())
    {
        this->cpuSolveFile_()
            << this->time().timeOutputValue()
            << "    " << solveChemistryCpuTime_ << endl;
    }

    if (this->mechRed_->log())
    {
        this->cpuReduceFile_()
            << this->time().timeOutputValue()
            << "    " << reduceMechCpuTime_ << endl;
    }

    if (this->tabulation_->active())
    {
        // Every time-step, look if the tabulation should be updated
        this->tabulation_->update();
        this->tabulationRemote_->update();

        // Write the performance of the tabulation
        this->tabulation_->writePerformance();

        if (this->tabulation_->log())
        {
            this->cpuRetrieveFile_()
                << this->time().timeOutputValue()
                << "    " << searchISATCpuTime_ << endl;

            this->cpuGrowFile_()
                << this->time().timeOutputValue()
                << "    " << growCpuTime_ << endl;

            this->cpuAddFile_()
                << this->time().timeOutputValue()
                << "    " << addNewLeafCpuTime_ << endl;

            // Aggregate per-step ISAT yiGuard diagnostics across ranks
            const label myRej =
                yiGuard.localRejNf + yiGuard.localRejUnder + yiGuard.localRejOver
              + yiGuard.lookupLRejNf + yiGuard.lookupLRejUnder + yiGuard.lookupLRejOver
              + yiGuard.lookupRRejNf + yiGuard.lookupRRejUnder + yiGuard.lookupRRejOver;
            label maxRej = myRej;
            reduce(maxRej, maxOp<label>());
            label maxRejRank =
                (myRej == maxRej && maxRej > 0) ? Pstream::myProcNo() : -1;
            reduce(maxRejRank, maxOp<label>());

            label lHit = yiGuard.localHits;
            label lNf = yiGuard.localRejNf;
            label lUn = yiGuard.localRejUnder;
            label lOv = yiGuard.localRejOver;
            label llHit = yiGuard.lookupLHits;
            label llNf = yiGuard.lookupLRejNf;
            label llUn = yiGuard.lookupLRejUnder;
            label llOv = yiGuard.lookupLRejOver;
            label lrHit = yiGuard.lookupRHits;
            label lrNf = yiGuard.lookupRRejNf;
            label lrUn = yiGuard.lookupRRejUnder;
            label lrOv = yiGuard.lookupRRejOver;
            scalar minYi = yiGuard.minYi;
            scalar maxYi = yiGuard.maxYi;

            reduce(lHit, sumOp<label>());
            reduce(lNf, sumOp<label>());
            reduce(lUn, sumOp<label>());
            reduce(lOv, sumOp<label>());
            reduce(llHit, sumOp<label>());
            reduce(llNf, sumOp<label>());
            reduce(llUn, sumOp<label>());
            reduce(llOv, sumOp<label>());
            reduce(lrHit, sumOp<label>());
            reduce(lrNf, sumOp<label>());
            reduce(lrUn, sumOp<label>());
            reduce(lrOv, sumOp<label>());
            reduce(minYi, minOp<scalar>());
            reduce(maxYi, maxOp<scalar>());

            const label lRej = lNf + lUn + lOv;
            const label llRej = llNf + llUn + llOv;
            const label lrRej = lrNf + lrUn + lrOv;
            const scalar dispMinYi = (minYi == GREAT) ? scalar(0) : minYi;
            const scalar dispMaxYi = (maxYi == -GREAT) ? scalar(0) : maxYi;

            Info<< "ISAT yiGuard (tol=" << yiGuard.tol
                << "): local[hit=" << lHit << ", rej=" << lRej
                << "(nf=" << lNf << ", <0=" << lUn << ", >1=" << lOv << ")]"
                << " lookupL[hit=" << llHit << ", rej=" << llRej
                << "(nf=" << llNf << ", <0=" << llUn << ", >1=" << llOv << ")]"
                << " lookupR[hit=" << lrHit << ", rej=" << lrRej
                << "(nf=" << lrNf << ", <0=" << lrUn << ", >1=" << lrOv << ")]"
                << " worst[minYi=" << dispMinYi << ", maxYi=" << dispMaxYi << "]"
                << " maxRejRank=" << maxRejRank << "(n=" << maxRej << ")"
                << endl;

            // Aggregate split local/remote solve & load-balance stats
            label lsN = yiGuard.localSolveN;
            scalar lsSum = yiGuard.localSolveTime;
            scalar lsMax = yiGuard.localSolveTime;
            label rsN = yiGuard.remoteSolveN;
            scalar rsSum = yiGuard.remoteSolveTime;
            scalar rsMax = yiGuard.remoteSolveTime;
            label sSum = yiGuard.sendCells;
            label sMax = yiGuard.sendCells;
            label rMax = yiGuard.recvCells;
            label raN = yiGuard.remoteAddN;
            scalar raMax = yiGuard.remoteAddTime;

            reduce(lsN, sumOp<label>());
            reduce(lsSum, sumOp<scalar>());
            reduce(lsMax, maxOp<scalar>());
            label lsMaxR = (yiGuard.localSolveTime == lsMax && lsMax > 0) ? Pstream::myProcNo() : -1;
            reduce(lsMaxR, maxOp<label>());

            reduce(rsN, sumOp<label>());
            reduce(rsSum, sumOp<scalar>());
            reduce(rsMax, maxOp<scalar>());
            label rsMaxR = (yiGuard.remoteSolveTime == rsMax && rsMax > 0) ? Pstream::myProcNo() : -1;
            reduce(rsMaxR, maxOp<label>());

            reduce(sSum, sumOp<label>());
            reduce(sMax, maxOp<label>());
            label sMaxR = (yiGuard.sendCells == sMax && sMax > 0) ? Pstream::myProcNo() : -1;
            reduce(sMaxR, maxOp<label>());

            reduce(rMax, maxOp<label>());
            label rMaxR = (yiGuard.recvCells == rMax && rMax > 0) ? Pstream::myProcNo() : -1;
            reduce(rMaxR, maxOp<label>());

            reduce(raN, sumOp<label>());
            reduce(raMax, maxOp<scalar>());

            Info<< "LBTDAC split: local[n=" << lsN << ", sum=" << lsSum
                << ", max=" << lsMax << "(r=" << lsMaxR << ")]"
                << " remote[n=" << rsN << ", sum=" << rsSum
                << ", max=" << rsMax << "(r=" << rsMaxR << ")]"
                << " send[sum=" << sSum << ", max=" << sMax << "(r=" << sMaxR << ")]"
                << " recv[max=" << rMax << "(r=" << rMaxR << ")]"
                << " updRemote=" << yiGuard.updateLocalTableForRemoteCells
                << "(n=" << raN << ", maxAdd=" << raMax << ")"
                << endl;
        }
    }

    if (reduced && nAvg && this->mechRed_->log())
    {
        // Write average number of species
        this->nActiveSpeciesFile_()
            << this->time().timeOutputValue()
            << "    " << nActiveSpecies/nAvg << endl;
    }

    if (reduced && Pstream::parRun())
    {
        List<bool> active(composition.active());
        Pstream::listCombineReduce(active, orEqOp<bool>());

        forAll(active, i)
        {
            if (active[i])
            {
                composition.setActive(i);
            }
        }
    }

    forAll(this->Y(), i)
    {
        if (composition.active(i))
        {
            this->Y()[i].writeOpt(IOobject::AUTO_WRITE);
        }
    }

    return deltaTMin;
}


template<class ReactionThermo, class ThermoType>
Foam::scalar Foam::LoadBalancedTDACChemistryModel<ReactionThermo, ThermoType>
::solve
(
    const scalar deltaT
)
{
    // Don't allow the time-step to change more than a factor of 2
    return min
    (
        this->solve<UniformField<scalar>>(UniformField<scalar>(deltaT)),
        2*deltaT
    );
}


template<class ReactionThermo, class ThermoType>
Foam::scalar Foam::LoadBalancedTDACChemistryModel<ReactionThermo, ThermoType>
::solve
(
    const scalarField& deltaT
)
{
    return this->solve<scalarField>(deltaT);
}

// ************************************************************************* //
