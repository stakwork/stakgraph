import { Component, OnInit, Input, Output, EventEmitter } from '@angular/core';
import { PeopleService } from '../people.service';
import { Person } from '../models/person.model';
import { CommonModule } from '@angular/common';
// @ast node: Class "PeopleListComponent"
// @ast node: Function "constructor"
// @ast node: Function "ngOnInit"
// @ast node: Function "deletePerson"
// @ast node: Import "import-imports-srctestingangularsrcapppeoplelistpeoplelistcomponentts-0"
// @ast node: Page "PeopleListComponent"
// @ast node: Var "people"
// @ast node: Var "maxItems"
// @ast node: Var "personDeleted"



@Component({
  selector: 'app-people-list',
  templateUrl: './people-list.component.html',
  styleUrls: ['./people-list.component.css'],
  imports: [ CommonModule ]

})
export class PeopleListComponent implements OnInit {
  people: Person[] = [];

  @Input()
  maxItems: number = 10;

  @Output()
  personDeleted = new EventEmitter<number>();

  constructor(private peopleService: PeopleService) {}

  ngOnInit() {
    this.peopleService.people$.subscribe(people => {
      this.people = people;
    });
  }

  deletePerson(id: number) {
    this.peopleService.deletePerson(id);
    this.personDeleted.emit(id);
  }
}
